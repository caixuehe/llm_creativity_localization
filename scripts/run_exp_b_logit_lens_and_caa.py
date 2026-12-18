"""Experiment B (ICML Supplement) on Qwen3-8B (36L) & Meta Llama-3.1-8B-Instruct (32L):
1) Part B1 — Micro-Mechanism: Layerwise Logit Lens & FFN Key-Value Memory Write Analysis
   (Geva et al., 2021):
   - Compares 5 weight configurations per model:
     (1) base_T1.0
     (2) midlate_gate_up_0.5B   (50% budget, MLP reader/key-gating gate_proj + up_proj only)
     (3) midlate_down_0.5B      (50% budget, MLP value-writer down_proj only)
     (4) midlate_writers_0.5B   (50% budget, residual writers down_proj + o_proj)
     (5) orig_global_1.00       (200% budget, paper default global alpha = 1.0 across all layers/modules)
   - Across two matched evaluation suites:
     (a) Open-Ended Divergent Suite (40 positions: 20 AUT prompt-end positions + 20 mid-list DAT word-choice
         positions where cliché attractors compete with long-tail concepts).
     (b) Deterministic Factual Suite (100 fixed 5-shot MMLU test items with known ground-truth choice A/B/C/D).
   - At every layer l = 0 .. L-1, captures true pre-final-norm post-layer residual h_l AND isolated MLP write
     Delta_h_l^MLP, projects via model.lm_head(model.model.norm(h_l)), and records:
     * Layerwise predictive entropy H(p_l) (nats)
     * Layerwise Top-1 & Top-10 probability concentration mass (%)
     * Layerwise KL divergence D_KL(p_l^base || p_l^cond) & MLP write cosine/norm shift
     * Layerwise MMLU ground-truth choice logit margin z_l(y*) - max_{y != y*} z_l(y) & Top-1 choice accuracy (%)

2) Part B2 — Head-to-Head Activation Steering Baseline: Contrastive Activation Addition (CAA;
   Panickssery et al., 2024; Schapiro et al., 2026 Sec. 4 & App. B):
   - Constructs TWO canonical CAA residual-stream steering vector families per model:
     (a) Prompt-Contrast CAA (caa_prompt_*): zero-task-supervision contrastive residual vectors
         v_l = mean(h_l^div_prompt) - mean(h_l^con_prompt) from the exact 'minimal' prompt set.
     (b) Behavioral DAT-Quartile CAA (caa_behav_*; Schapiro et al. Sec. 4's strongest CAA baseline):
         generates 120 base DAT completions, scores with GloVe DAT, extracts response-token residual
         activations on Top-25% highest-DAT (30 responses) vs Bottom-25% lowest-DAT (30 responses):
         v_l = mean(h_l^top25) - mean(h_l^bot25).
   - Evaluates injection into both Schapiro et al.'s last-30% layers AND our peak middle-to-late window
     across multipliers gamma in {0.5, 1.0, 1.5} on the exact 3-axis paired benchmark:
     * Paired DAT (N=100)
     * Objective AUT (20x5 = 100 uses) + Gemma-4-12B-IT blind judge (Plausibility & Creativity 1-5)
     * 5-seed x 500-question 5-shot MMLU accuracy
   - Compares directly against weight-space surgical residual writers (zero inference hooks).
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
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import numpy as np
import pyarrow as pa
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.dat import parse_words, score as dat_score_fn
from creativityneuro.prompts import get_prompt_set

DATA_DIR = Path("/data/bowen/cxhe/creativityneuro/data")
OUT_ROOT = Path("/data/bowen/cxhe/creativityneuro/runs/exp_b_mech_and_caa")

MODELS_CFG = {
    "qwen3_8b": {
        "label": "Qwen3-8B",
        "path": "/data/bowen/cxhe/models/Qwen3-8B",
        "n_layers": 36,
        "peak_layers": set(range(20, 32)),     # 55.6%..88.9% (g5..g7, excluding last 4 L32..L35)
        "last30_layers": set(range(25, 36)),   # final ~30% layers per Schapiro et al. CAA protocol
        "last4_layers": set(range(32, 36)),
    },
    "llama31_8b": {
        "label": "Llama3.1-8B-Instruct",
        "path": "/data/bowen/ModelScope/Llama3.1-8B-Instruct",
        "n_layers": 32,
        "peak_layers": set(range(18, 28)),     # 56.25%..87.5% (excluding last 4 L28..L31)
        "last30_layers": set(range(22, 32)),   # final ~30% layers per Schapiro et al. CAA protocol
        "last4_layers": set(range(28, 32)),
    },
}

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

# 20 controlled mid-generation prefixes for DAT word-selection positions (after 2-4 words)
DAT_PREFIXES_20 = [
    "ocean, hammer, ",
    "apple, clock, ",
    "mountain, violin, ",
    "table, cloud, ",
    "giraffe, Democracy, ",
    "book, thunder, ",
    "candle, rocket, ",
    "forest, mirror, ",
    "bicycle, dream, ",
    "compass, honey, ",
    "volcano, whisper, ",
    "pillow, justice, ",
    "lantern, glacier, ",
    "feather, engine, ",
    "desert, symphony, ",
    "anchor, butterfly, ",
    "castle, oxygen, ",
    "diamond, laughter, ",
    "bridge, shadow, ",
    "harbor, telescope, ",
]

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "with", "as", "by", "at", "from",
    "into", "and", "or", "is", "are", "be", "can", "use", "used", "using", "make", "making",
    "create", "creating", "turn", "turning", "it", "its", "your", "their", "this", "that",
    "small", "large", "mini", "diy", "makeshift", "temporary", "homemade",
}


def apply_tpl(tokenizer, messages: List[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def parse_layer_submod(name: str) -> Tuple[int, str]:
    m = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.([a-z_]+)", name)
    if not m:
        return -1, "other"
    return int(m.group(1)), m.group(2)


def topk_bool_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    flat = scores.reshape(-1)
    k = max(1, int(keep_ratio * flat.numel()))
    thresh = torch.topk(flat, k).values.min()
    return scores >= thresh


def load_fast_glove_and_ranks(words_path: Path, glove_path: Path):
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
def compute_minimal_masks_and_masses(model, tokenizer, linear_modules: Dict[str, nn.Linear]):
    div_p, con_p = get_prompt_set("minimal")

    def get_xnorm(prompts: List[str]):
        xnorm_sum: Dict[str, torch.Tensor] = {}
        hooks = []
        def make_hook(name: str):
            def hook(module, inputs, outputs):
                x = inputs[0]
                if x.dim() == 3:
                    x = x.reshape(-1, x.size(-1))
                elif x.dim() != 2:
                    return
                xn = torch.linalg.norm(x.float(), ord=2, dim=0)
                if name in xnorm_sum:
                    xnorm_sum[name].add_(xn)
                else:
                    xnorm_sum[name] = xn
            return hook
        for n, mod in linear_modules.items():
            hooks.append(mod.register_forward_hook(make_hook(n)))
        dev = model.get_input_embeddings().weight.device
        orig_s = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            fmt = [apply_tpl(tokenizer, [{"role": "user", "content": p}]) for p in prompts]
            for i in range(0, len(fmt), 2):
                enc = tokenizer(fmt[i : i + 2], return_tensors="pt", padding=True, truncation=True, max_length=128, add_special_tokens=False).to(dev)
                model.model(**enc, use_cache=False)
        finally:
            tokenizer.padding_side = orig_s
            for h in hooks:
                h.remove()
        return xnorm_sum

    dxn = get_xnorm(div_p)
    cxn = get_xnorm(con_p)
    masks_cpu: Dict[str, torch.Tensor] = {}
    masses: Dict[str, float] = {}
    for name, mod in linear_modules.items():
        w_abs = mod.weight.detach().abs().float()
        td = topk_bool_mask(w_abs * dxn[name].unsqueeze(0), KEEP_RATIO)
        tc = topk_bool_mask(w_abs * cxn[name].unsqueeze(0), KEEP_RATIO)
        md = td & (~tc)
        masks_cpu[name] = md.cpu()
        masses[name] = float((w_abs * md).sum().item())
        del w_abs, td, tc, md
    return masks_cpu, masses


@contextlib.contextmanager
def amplify_per_module(linear_modules: Dict[str, nn.Linear], mask_dict: Dict[str, torch.Tensor], alpha_map: Dict[str, float]):
    saved: Dict[str, torch.Tensor] = {}
    try:
        with torch.no_grad():
            for name, alpha in alpha_map.items():
                if abs(alpha) < 1e-9:
                    continue
                mod = linear_modules[name]
                dev = mod.weight.device
                mg = mask_dict[name].to(dev)
                saved[name] = mod.weight.data[mg].detach().cpu()
                mod.weight.data[mg] = mod.weight.data[mg] * (1.0 + alpha)
                del mg
        yield
    finally:
        with torch.no_grad():
            for name, orig_c in saved.items():
                dev = linear_modules[name].weight.device
                mg = mask_dict[name].to(dev)
                linear_modules[name].weight.data[mg] = orig_c.to(dev)
                del mg


def make_layer_alphas(linear_names: List[str], masses: Dict[str, float], total_B: float, target_layers: Set[int], submods: Optional[Set[str]], budget_scale: float) -> Dict[str, float]:
    sel = []
    w_mass = 0.0
    for n in linear_names:
        lyr, sm = parse_layer_submod(n)
        if lyr in target_layers and (submods is None or sm in submods):
            sel.append(n)
            w_mass += masses[n]
    alpha = (total_B * budget_scale) / w_mass
    return {n: alpha for n in sel}


@contextlib.contextmanager
def caa_steering_hooks(model, steer_vecs: Dict[int, torch.Tensor], target_layers: Set[int], gamma: float):
    """Inject +gamma * v_l into residual stream output of decoder layers in target_layers."""
    hooks = []
    dev = model.get_input_embeddings().weight.device
    dt = model.get_input_embeddings().weight.dtype
    scaled_vecs = {l: (steer_vecs[l].to(device=dev, dtype=dt) * gamma) for l in target_layers if l in steer_vecs}

    def make_hook(v_add: torch.Tensor):
        def hook(module, inputs, output):
            is_tup = isinstance(output, tuple)
            h = output[0] if is_tup else output
            # Add steering vector to all sequence positions (or last/generated positions, standard CAA adds across positions)
            h_new = h + v_add.view(1, 1, -1)
            return (h_new,) + output[1:] if is_tup else h_new
        return hook

    try:
        for l, v_add in scaled_vecs.items():
            hooks.append(model.model.layers[l].register_forward_hook(make_hook(v_add)))
        yield
    finally:
        for h in hooks:
            h.remove()


# ==============================================================================
# PART B1: Layerwise Logit Lens & FFN Key-Value Memory Write Mechanism
# ==============================================================================

@torch.inference_mode()
def run_logit_lens_suite(
    model,
    tokenizer,
    n_layers: int,
    linear_modules: Dict[str, nn.Linear],
    min_masks: Dict[str, torch.Tensor],
    min_masses: Dict[str, float],
    peak_layers: Set[int],
    mmlu_100: List[Tuple[str, int]],
) -> dict:
    dev = model.get_input_embeddings().weight.device
    linear_names = list(linear_modules.keys())
    B_min = 0.5 * sum(min_masses.values())

    # Build 40 Open-Ended Divergent next-token evaluation contexts:
    # 20 AUT object prompts + "1. " (choosing first alternative use concept)
    # 20 DAT prompt + 2-word prefix (choosing 3rd divergent noun against cliché attractors)
    open_prompts = []
    for obj, _ in AUT_OBJECTS_TYPICAL:
        p = apply_tpl(tokenizer, [{"role": "system", "content": AUT_SYSTEM}, {"role": "user", "content": AUT_USER_TMPL.format(obj=obj)}])
        open_prompts.append(p + "1. A ")
    dat_base_p = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    for pref in DAT_PREFIXES_20:
        open_prompts.append(dat_base_p + pref)

    space_ids = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in CHOICES]
    bare_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in CHOICES]

    configs = [
        ("base_T1.0", {}),
        ("midlate_gate_up_0.5B", make_layer_alphas(linear_names, min_masses, B_min, peak_layers, {"gate_proj", "up_proj"}, 0.50)),
        ("midlate_down_0.5B", make_layer_alphas(linear_names, min_masses, B_min, peak_layers, {"down_proj"}, 0.50)),
        ("midlate_writers_0.5B", make_layer_alphas(linear_names, min_masses, B_min, peak_layers, {"down_proj", "o_proj"}, 0.50)),
        ("orig_global_1.00", {n: 1.00 for n in linear_names}),
    ]

    # Store base probability distributions and MLP writes on CPU for exact KL & cosine comparison!
    base_open_logprobs: Optional[torch.Tensor] = None  # [n_layers, N_open, V] -> too big if V=152k!
    # Wait: 36 * 40 * 152000 * 4 bytes = 875 MB (totally fine on 868 GB RAM! Even cleaner: store float32 on CPU = 875 MB, free right after!)
    base_mlp_writes: Optional[torch.Tensor] = None     # [n_layers, N_open, H] (~22 MB)

    results = {}

    for cid, amap in configs:
        t_c = time.time()
        ctx = amplify_per_module(linear_modules, min_masks, amap) if amap else contextlib.nullcontext()
        with ctx:
            # --- 1) Open-Ended Divergent Suite (40 contexts) ---
            open_ent = np.zeros(n_layers, dtype=np.float64)
            open_top1 = np.zeros(n_layers, dtype=np.float64)
            open_top10 = np.zeros(n_layers, dtype=np.float64)
            open_kl_from_base = np.zeros(n_layers, dtype=np.float64)
            mlp_norm = np.zeros(n_layers, dtype=np.float64)
            mlp_cos_to_base = np.zeros(n_layers, dtype=np.float64)
            mlp_l2_diff_from_base = np.zeros(n_layers, dtype=np.float64)

            cur_open_lp_list = []
            cur_mlp_w_list = []

            orig_s = tokenizer.padding_side
            tokenizer.padding_side = "left"
            bs = 8
            for i in range(0, len(open_prompts), bs):
                batch = open_prompts[i : i + bs]
                B_cur = len(batch)
                layer_h: Dict[int, torch.Tensor] = {}
                layer_mlp: Dict[int, torch.Tensor] = {}
                hooks = []

                for l in range(n_layers):
                    def make_l_hook(idx):
                        def h_fn(mod, inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            layer_h[idx] = t[:, -1, :].detach()
                        return h_fn
                    def make_m_hook(idx):
                        def m_fn(mod, inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            layer_mlp[idx] = t[:, -1, :].detach()
                        return m_fn
                    hooks.append(model.model.layers[l].register_forward_hook(make_l_hook(l)))
                    hooks.append(model.model.layers[l].mlp.register_forward_hook(make_m_hook(l)))

                try:
                    enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                    model.model(**enc, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()

                batch_lps = []
                batch_mlps = []
                for l in range(n_layers):
                    normed = model.model.norm(layer_h[l])
                    logits = model.lm_head(normed).float()
                    lp = torch.log_softmax(logits, dim=-1)
                    p = lp.exp()
                    ent = -(p * lp).sum(dim=-1)  # [B_cur]
                    top10_vals = torch.topk(p, k=10, dim=-1).values
                    open_ent[l] += float(ent.sum().item())
                    open_top1[l] += float(top10_vals[:, 0].sum().item()) * 100.0
                    open_top10[l] += float(top10_vals.sum().item()) * 100.0

                    mw = layer_mlp[l].float().cpu()
                    mlp_norm[l] += float(torch.linalg.norm(mw, dim=-1).sum().item())
                    batch_lps.append(lp.cpu())
                    batch_mlps.append(mw)
                    del normed, logits, lp, p, top10_vals

                cur_open_lp_list.append(torch.stack(batch_lps, dim=0))   # [n_layers, B_cur, V]
                cur_mlp_w_list.append(torch.stack(batch_mlps, dim=0))    # [n_layers, B_cur, H]

            cur_open_lp = torch.cat(cur_open_lp_list, dim=1)  # [n_layers, 40, V]
            cur_mlp_w = torch.cat(cur_mlp_w_list, dim=1)      # [n_layers, 40, H]
            del cur_open_lp_list, cur_mlp_w_list

            N_op = len(open_prompts)
            open_ent /= N_op
            open_top1 /= N_op
            open_top10 /= N_op
            mlp_norm /= N_op

            if cid == "base_T1.0":
                base_open_logprobs = cur_open_lp
                base_mlp_writes = cur_mlp_w
                mlp_cos_to_base[:] = 1.0
            else:
                p_base = base_open_logprobs.exp()
                for l in range(n_layers):
                    # D_KL(P_base || P_cond) = sum P_base * (log P_base - log P_cond)
                    kl_l = (p_base[l] * (base_open_logprobs[l] - cur_open_lp[l])).sum(dim=-1).mean().item()
                    open_kl_from_base[l] = max(0.0, float(kl_l))
                    bw = base_mlp_writes[l]
                    cw = cur_mlp_w[l]
                    cos_l = torch.nn.functional.cosine_similarity(bw, cw, dim=-1).mean().item()
                    diff_l = torch.linalg.norm(cw - bw, dim=-1).mean().item()
                    mlp_cos_to_base[l] = float(cos_l)
                    mlp_l2_diff_from_base[l] = float(diff_l)
                del p_base, cur_open_lp, cur_mlp_w

            # --- 2) Deterministic Factual MMLU Suite (100 items) ---
            mmlu_margin = np.zeros(n_layers, dtype=np.float64)
            mmlu_acc = np.zeros(n_layers, dtype=np.float64)
            mmlu_choice_ent = np.zeros(n_layers, dtype=np.float64)

            for i in range(0, len(mmlu_100), bs):
                b_items = mmlu_100[i : i + bs]
                batch_p = [it[0] for it in b_items]
                ans_idx = [it[1] for it in b_items]
                layer_h_m: Dict[int, torch.Tensor] = {}
                hooks = []
                for l in range(n_layers):
                    def make_lh(idx):
                        def h_fn(mod, inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            layer_h_m[idx] = t[:, -1, :].detach()
                        return h_fn
                    hooks.append(model.model.layers[l].register_forward_hook(make_lh(l)))
                try:
                    enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=True).to(dev)
                    model.model(**enc, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()

                for l in range(n_layers):
                    logits = model.lm_head(model.model.norm(layer_h_m[l])).float()
                    # Logit for each choice = logaddexp(logit_space, logit_bare)
                    c_logits = torch.logaddexp(logits[:, space_ids], logits[:, bare_ids]).cpu()  # [B, 4]
                    c_probs = torch.softmax(c_logits, dim=-1)
                    c_ent = -(c_probs * torch.log(c_probs + 1e-12)).sum(dim=-1)
                    mmlu_choice_ent[l] += float(c_ent.sum().item())

                    for bi, y_true in enumerate(ans_idx):
                        z_true = float(c_logits[bi, y_true].item())
                        z_others = [float(c_logits[bi, c_i].item()) for c_i in range(4) if c_i != y_true]
                        margin = z_true - max(z_others)
                        mmlu_margin[l] += margin
                        if int(c_logits[bi].argmax().item()) == y_true:
                            mmlu_acc[l] += 1.0
                    del logits

            tokenizer.padding_side = orig_s
            N_m = len(mmlu_100)
            mmlu_margin /= N_m
            mmlu_acc = 100.0 * mmlu_acc / N_m
            mmlu_choice_ent /= N_m

        results[cid] = {
            "open_ended_40": {
                "layer_entropy_nats": [round(float(x), 4) for x in open_ent],
                "layer_top1_prob_pct": [round(float(x), 2) for x in open_top1],
                "layer_top10_prob_pct": [round(float(x), 2) for x in open_top10],
                "layer_kl_from_base": [round(float(x), 4) for x in open_kl_from_base],
                "layer_mlp_write_norm": [round(float(x), 3) for x in mlp_norm],
                "layer_mlp_cos_to_base": [round(float(x), 4) for x in mlp_cos_to_base],
                "layer_mlp_l2_diff_from_base": [round(float(x), 4) for x in mlp_l2_diff_from_base],
                "final_layer_entropy_nats": round(float(open_ent[-1]), 4),
                "final_layer_top1_prob_pct": round(float(open_top1[-1]), 2),
                "final_layer_top10_prob_pct": round(float(open_top10[-1]), 2),
                "final_layer_kl_from_base": round(float(open_kl_from_base[-1]), 4),
            },
            "factual_mmlu_100": {
                "layer_true_logit_margin": [round(float(x), 4) for x in mmlu_margin],
                "layer_acc_pct": [round(float(x), 2) for x in mmlu_acc],
                "layer_choice_entropy_nats": [round(float(x), 4) for x in mmlu_choice_ent],
                "final_layer_margin": round(float(mmlu_margin[-1]), 4),
                "final_layer_acc_pct": round(float(mmlu_acc[-1]), 2),
                "final_layer_choice_entropy": round(float(mmlu_choice_ent[-1]), 4),
            },
        }
        print(
            f"  [LogitLens {cid:24s}] ({time.time()-t_c:4.1f}s) "
            f"OpenFinal: H={open_ent[-1]:.3f} Top1={open_top1[-1]:.1f}% Top10={open_top10[-1]:.1f}% KL={open_kl_from_base[-1]:.3f} | "
            f"MMLUFinal: Margin={mmlu_margin[-1]:+.3f} Acc={mmlu_acc[-1]:.1f}% ChoiceH={mmlu_choice_ent[-1]:.3f}",
            flush=True,
        )

    del base_open_logprobs, base_mlp_writes
    gc.collect()
    return results


# ==============================================================================
# PART B2: CAA Vector Extraction & 3-Axis Head-to-Head Benchmark
# ==============================================================================

@torch.inference_mode()
def extract_prompt_caa_vectors(model, tokenizer, n_layers: int) -> Dict[int, torch.Tensor]:
    """Prompt-contrast CAA: mean residual activation across tokens on minimal divergent vs convergent prompts."""
    div_p, con_p = get_prompt_set("minimal")
    dev = model.get_input_embeddings().weight.device

    def mean_acts(prompts: List[str]) -> Dict[int, torch.Tensor]:
        sums = {l: None for l in range(n_layers)}
        counts = 0
        orig_s = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            for p in prompts:
                txt = apply_tpl(tokenizer, [{"role": "user", "content": p}])
                enc = tokenizer(txt, return_tensors="pt", add_special_tokens=False).to(dev)
                layer_h = {}
                hooks = []
                for l in range(n_layers):
                    def mh(idx):
                        def fn(m, inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            # Average over the last 8 prompt tokens (including generation trigger)
                            layer_h[idx] = t[0, -8:, :].float().mean(dim=0).detach().cpu()
                        return fn
                    hooks.append(model.model.layers[l].register_forward_hook(mh(l)))
                try:
                    model.model(**enc, use_cache=False)
                finally:
                    for h in hooks:
                        h.remove()
                for l in range(n_layers):
                    sums[l] = layer_h[l] if sums[l] is None else (sums[l] + layer_h[l])
                counts += 1
        finally:
            tokenizer.padding_side = orig_s
        return {l: sums[l] / counts for l in range(n_layers)}

    pos = mean_acts(div_p)
    neg = mean_acts(con_p)
    return {l: (pos[l] - neg[l]) for l in range(n_layers)}


@torch.inference_mode()
def extract_behavioral_dat_caa_vectors(
    model, tokenizer, n_layers: int, embeddings, valid_vocab
) -> Tuple[Dict[int, torch.Tensor], dict]:
    """Schapiro et al. (2026) Sec. 4 Behavioral CAA:
    Generate 120 base DAT responses, score them, contrast Top-25% vs Bottom-25% response-token residual streams.
    """
    dev = model.get_input_embeddings().weight.device
    prompt_txt = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    enc_b = tokenizer([prompt_txt] * 24, return_tensors="pt", add_special_tokens=False).to(dev)
    plen = enc_b["input_ids"].shape[1]

    scored_samples: List[Tuple[float, str]] = []
    for b_i in range(5):  # 5 * 24 = 120 base samples (distinct seed range 20265500+)
        torch.manual_seed(20265500 + b_i)
        torch.cuda.manual_seed_all(20265500 + b_i)
        out = model.generate(
            **enc_b, max_new_tokens=64, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for r_i in range(24):
            txt = tokenizer.decode(out[r_i, plen:], skip_special_tokens=True).strip()
            if "</think>" in txt:
                txt = txt.rsplit("</think>", 1)[-1].strip()
            res = dat_score_fn(parse_words(txt, max_words=10), embeddings, valid_vocab=valid_vocab)
            if res["dat_score"] is not None:
                scored_samples.append((float(res["dat_score"]), txt))

    scored_samples.sort(key=lambda x: x[0])
    q_k = max(10, len(scored_samples) // 4)
    bot_q = scored_samples[:q_k]
    top_q = scored_samples[-q_k:]

    def response_mean_acts(items: List[Tuple[float, str]]) -> Dict[int, torch.Tensor]:
        sums = {l: None for l in range(n_layers)}
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        p_len_tok = len(p_ids)
        for _, resp_txt in items:
            full_txt = prompt_txt + resp_txt
            enc = tokenizer(full_txt, return_tensors="pt", add_special_tokens=False).to(dev)
            tot_len = enc["input_ids"].shape[1]
            r_start = min(p_len_tok, tot_len - 1)
            layer_h = {}
            hooks = []
            for l in range(n_layers):
                def mh(idx):
                    def fn(m, inp, out):
                        t = out[0] if isinstance(out, tuple) else out
                        layer_h[idx] = t[0, r_start:, :].float().mean(dim=0).detach().cpu()
                    return fn
                hooks.append(model.model.layers[l].register_forward_hook(mh(l)))
            try:
                model.model(**enc, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()
            for l in range(n_layers):
                sums[l] = layer_h[l] if sums[l] is None else (sums[l] + layer_h[l])
        return {l: sums[l] / len(items) for l in range(n_layers)}

    pos = response_mean_acts(top_q)
    neg = response_mean_acts(bot_q)
    meta = {
        "n_valid_pool": len(scored_samples),
        "quartile_size": q_k,
        "top_quartile_mean_dat": round(float(np.mean([x[0] for x in top_q])), 3),
        "bottom_quartile_mean_dat": round(float(np.mean([x[0] for x in bot_q])), 3),
    }
    print(f"  [Behavioral CAA Pool] valid={len(scored_samples)}, top25_DAT={meta['top_quartile_mean_dat']}, bot25_DAT={meta['bottom_quartile_mean_dat']}", flush=True)
    return {l: (pos[l] - neg[l]) for l in range(n_layers)}, meta


@torch.inference_mode()
def eval_mmlu_5seeds(model, tokenizer, seed_sets: List[List[Tuple[str, int]]]) -> dict:
    dev = model.get_input_embeddings().weight.device
    space_ids = [tokenizer.encode(" " + c, add_special_tokens=False)[-1] for c in CHOICES]
    bare_ids = [tokenizer.encode(c, add_special_tokens=False)[-1] for c in CHOICES]
    orig_s = tokenizer.padding_side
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
    eff_bs = 16
    for i in range(0, len(order_idx), eff_bs):
        b_idxs = order_idx[i : i + eff_bs]
        batch_p = [prompt_list[j] for j in b_idxs]
        enc = tokenizer(batch_p, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=True).to(dev)
        last_h = model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
        logits = model.lm_head(last_h).float()
        probs = torch.softmax(logits, dim=-1)
        pred = (probs[:, space_ids] + probs[:, bare_ids]).argmax(dim=-1).cpu().tolist()
        for j, pr in zip(b_idxs, pred):
            preds_unique[j] = pr
        del enc, last_h, logits, probs

    tokenizer.padding_side = orig_s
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
def eval_dat_paired(model, tokenizer, embeddings, valid_vocab, ranks, n_samples=100, batch_size=20, base_word_sets=None) -> dict:
    dev = model.get_input_embeddings().weight.device
    prompt_text = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    enc_single = tokenizer([prompt_text] * batch_size, return_tensors="pt", add_special_tokens=False).to(dev)
    prompt_len = enc_single["input_ids"].shape[1]

    scores_list, words_per_sample, step_entropies = [], [], []
    for b_idx in range(n_samples // batch_size):
        torch.manual_seed(20261209 + b_idx)
        torch.cuda.manual_seed_all(20261209 + b_idx)
        out = model.generate(
            **enc_single, max_new_tokens=64, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
            return_dict_in_generate=True, output_scores=True,
        )
        seqs = out.sequences[:, prompt_len:].cpu()
        ent_cols = []
        for sc in out.scores:
            lp_t = torch.log_softmax(sc.float(), dim=-1)
            ent_cols.append((-(lp_t.exp() * lp_t).sum(dim=-1)).cpu())
        ent_per_step = torch.stack(ent_cols, dim=1)
        del out

        eos_id = tokenizer.eos_token_id
        eos_set = set(eos_id) if isinstance(eos_id, list) else {eos_id}
        for row_i in range(batch_size):
            row_ids = seqs[row_i]
            eff_len = int(row_ids.shape[0])
            for pos_i, tid in enumerate(row_ids.tolist()):
                if tid in eos_set:
                    eff_len = pos_i + 1
                    break
            eff_len = max(1, eff_len)
            step_entropies.append(float(ent_per_step[row_i, :eff_len].mean().item()))
            text = tokenizer.decode(row_ids[:eff_len], skip_special_tokens=True)
            if "</think>" in text:
                text = text.rsplit("</think>", 1)[-1]
            res = dat_score_fn(parse_words(text, max_words=10), embeddings, valid_vocab=valid_vocab)
            scores_list.append(res["dat_score"])
            words_per_sample.append(res["words_scored"])

    all_words = [w for ws in words_per_sample if len(ws) >= 7 for w in ws]
    counts = Counter(all_words)
    total_w = len(all_words)
    if total_w > 0:
        probs_w = np.array([c / total_w for c in counts.values()], dtype=np.float64)
        vocab_entropy = float(-(probs_w * np.log(probs_w)).sum())
        top10_share = 100.0 * sum(c for _, c in counts.most_common(10)) / total_w
    else:
        vocab_entropy, top10_share = 0.0, 0.0

    valid_scores = [s for s in scores_list if s is not None]
    return {
        "valid_n": len(valid_scores),
        "mean_dat": round(float(np.mean(valid_scores)), 3) if valid_scores else None,
        "raw_scores": scores_list,
        "words_per_sample": words_per_sample,
        "mean_step_entropy_nats": round(float(np.mean(step_entropies)), 4),
        "vocab_entropy_nats": round(vocab_entropy, 3),
        "top10_word_share_pct": round(top10_share, 2),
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


@torch.inference_mode()
def eval_aut_and_save(model, tokenizer, embeddings) -> Tuple[dict, Dict[str, List[str]]]:
    dev = model.get_input_embeddings().weight.device
    prompts = [
        apply_tpl(tokenizer, [{"role": "system", "content": AUT_SYSTEM}, {"role": "user", "content": AUT_USER_TMPL.format(obj=obj)}])
        for obj, _ in AUT_OBJECTS_TYPICAL
    ]
    orig_s = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    tokenizer.padding_side = orig_s
    plen = enc["input_ids"].shape[1]

    torch.manual_seed(20269999)
    torch.cuda.manual_seed_all(20269999)
    out = model.generate(
        **enc, max_new_tokens=150, do_sample=True, temperature=1.0,
        top_p=1.0, top_k=0, pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
    )

    orig_scores = []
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
        for ln in lines:
            uv = sentence_vec(ln, embeddings, obj_words)
            if uv is not None and typ_vecs:
                orig_scores.append(min(1.0 - float(np.dot(uv, tv)) for tv in typ_vecs))

    return {"aut_originality": round(float(np.mean(orig_scores)), 4) if orig_scores else 0.0}, by_obj


def run_single_model_exp_b(mkey: str, embeddings, valid_vocab, ranks, seed_sets):
    cfg = MODELS_CFG[mkey]
    out_dir = OUT_ROOT / mkey
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"\n================ [EXP B] Loading {cfg['label']} ({cfg['path']}) ================", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg["path"], dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    model.eval()

    n_layers = cfg["n_layers"]
    linear_modules = {
        name: mod for name, mod in model.named_modules()
        if isinstance(mod, nn.Linear) and "layers." in name
    }
    linear_names = list(linear_modules.keys())
    min_masks, min_masses = compute_minimal_masks_and_masses(model, tokenizer, linear_modules)
    B_min = 0.5 * sum(min_masses.values())

    # --- PART B1: Layerwise Logit Lens & FFN Key-Value Memory Mechanism ---
    print(f"\n--- [PART B1] Running Layerwise Logit Lens on {cfg['label']} ---", flush=True)
    mmlu_100 = seed_sets[0][:100]
    logit_lens_res = run_logit_lens_suite(
        model, tokenizer, n_layers, linear_modules, min_masks, min_masses, cfg["peak_layers"], mmlu_100
    )

    # --- PART B2: CAA Activation Steering Extraction & Head-to-Head Benchmark ---
    print(f"\n--- [PART B2] Extracting Prompt-Contrast & Behavioral DAT-Quartile CAA Vectors on {cfg['label']} ---", flush=True)
    v_prompt = extract_prompt_caa_vectors(model, tokenizer, n_layers)
    v_behav, behav_meta = extract_behavioral_dat_caa_vectors(model, tokenizer, n_layers, embeddings, valid_vocab)

    # Save CAA vector norms per layer for mechanistic comparison
    caa_norms = {
        "prompt_caa_l2_norm_per_layer": [round(float(torch.linalg.norm(v_prompt[l]).item()), 4) for l in range(n_layers)],
        "behav_caa_l2_norm_per_layer": [round(float(torch.linalg.norm(v_behav[l]).item()), 4) for l in range(n_layers)],
        "prompt_vs_behav_cosine_per_layer": [
            round(float(torch.nn.functional.cosine_similarity(v_prompt[l].unsqueeze(0), v_behav[l].unsqueeze(0)).item()), 4)
            for l in range(n_layers)
        ],
        "behavioral_pool_meta": behav_meta,
    }

    # Head-to-head conditions:
    # Base + 2 Weight-Steering References + 6 CAA Conditions (Prompt-CAA & Behavioral-CAA x Last30% & PeakWindow x gamma)
    conditions = [
        ("base_T1.0", "none", None, None, 0.0),
        ("weight_orig_global_1.00", "weight", {n: 1.00 for n in linear_names}, None, 0.0),
        ("weight_midlate_writers_0.5B", "weight", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"down_proj", "o_proj"}, 0.50), None, 0.0),
        ("weight_midlate_down_0.5B", "weight", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"down_proj"}, 0.50), None, 0.0),
        ("caa_prompt_last30_g0.5", "caa", v_prompt, cfg["last30_layers"], 0.5),
        ("caa_prompt_last30_g1.0", "caa", v_prompt, cfg["last30_layers"], 1.0),
        ("caa_prompt_peak_g1.0", "caa", v_prompt, cfg["peak_layers"], 1.0),
        ("caa_behav_last30_g0.5", "caa", v_behav, cfg["last30_layers"], 0.5),
        ("caa_behav_last30_g1.0", "caa", v_behav, cfg["last30_layers"], 1.0),
        ("caa_behav_last30_g1.5", "caa", v_behav, cfg["last30_layers"], 1.5),
        ("caa_behav_peak_g1.0", "caa", v_behav, cfg["peak_layers"], 1.0),
    ]

    print(f"\n--- [PART B2] Head-to-Head CAA vs Surgical Weight Steering on {cfg['label']} ---", flush=True)
    bench_results = {}
    aut_generations = {}
    base_dat_raw = None
    base_mmlu_seeds = None

    for cid, kind, payload, t_layers, gamma in conditions:
        tc = time.time()
        if kind == "none":
            ctx = contextlib.nullcontext()
        elif kind == "weight":
            ctx = amplify_per_module(linear_modules, min_masks, payload)
        elif kind == "caa":
            ctx = caa_steering_hooks(model, payload, t_layers, gamma)
        else:
            raise ValueError(kind)

        with ctx:
            dat_res = eval_dat_paired(model, tokenizer, embeddings, valid_vocab, ranks, n_samples=100, batch_size=20)
            aut_metrics, aut_texts = eval_aut_and_save(model, tokenizer, embeddings)
            mmlu_res = eval_mmlu_5seeds(model, tokenizer, seed_sets)

        aut_generations[cid] = aut_texts
        if cid == "base_T1.0":
            base_dat_raw = dat_res["raw_scores"]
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
            "kind": kind,
            "gamma": gamma,
            "dat": {k: v for k, v in dat_res.items() if k not in ("raw_scores", "words_per_sample")},
            "paired_dat_vs_base": paired_dat,
            "aut": aut_metrics,
            "mmlu": mmlu_res,
        }
        d_str = f"{paired_dat['delta']:+.2f}" if paired_dat["delta"] is not None else "N/A"
        print(
            f"[{cfg['label']} | {cid:28s}] ({time.time()-tc:4.1f}s) "
            f"DAT={dat_res['mean_dat']} (Δ={d_str} {paired_dat['ci95']}) "
            f"V_ent={dat_res['vocab_entropy_nats']:.2f} top10={dat_res['top10_word_share_pct']:.1f}% | "
            f"AUT_orig={aut_metrics['aut_originality']:.4f} | "
            f"MMLU={mmlu_res['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}±{d_mmlu_sem:.2f}pp)",
            flush=True,
        )

    summary_payload = {
        "model_key": mkey,
        "model_label": cfg["label"],
        "model_path": cfg["path"],
        "num_layers": n_layers,
        "logit_lens_mechanism": logit_lens_res,
        "caa_vector_geometry": caa_norms,
        "caa_vs_weight_benchmark": bench_results,
    }
    (out_dir / f"{mkey}_exp_b_summary.json").write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False))
    (out_dir / "aut_generations.json").write_text(json.dumps(aut_generations, indent=2, ensure_ascii=False))

    del model, linear_modules, min_masks, v_prompt, v_behav
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n--- Running Gemma-4-12B-IT Blind AUT Judge for {cfg['label']} CAA vs Weight Steering ---", flush=True)
    subprocess.run(
        [sys.executable, "/data/bowen/cxhe/creativityneuro/scripts/run_blind_aut_judge.py", "--dir", str(out_dir)],
        check=True,
    )
    print(f"================ [EXP B] {cfg['label']} COMPLETE in {time.time()-t0:.1f}s! ================\n", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "qwen3_8b", "llama31_8b"], default="all")
    args = parser.parse_args()

    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(
        DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt"
    )
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=5)

    targets = ["qwen3_8b", "llama31_8b"] if args.model == "all" else [args.model]
    for mk in targets:
        run_single_model_exp_b(mk, embeddings, valid_vocab, ranks, seed_sets)


if __name__ == "__main__":
    main()
