"""Experiment C (ICML Supplement) on Qwen3-8B (36L) & Meta Llama-3.1-8B-Instruct (32L):
1) Part C1 — Open-Ended Paragraph-Length Creative Generation & Response-Level Mode Collapse
   (following Schapiro et al., 2026 Sec. 5-6 & App. E.3):
   - Task Task (TT): N=40 independent open-ended creative game-show challenge tasks (2-4 sentences, T=1.0).
   - Creative Micro-Story Writing (Story): 15 open-ended story premises x 5 independent samples = 75 stories (T=1.0).
   - Evaluates 5 head-to-head conditions per model:
     (1) base_T1.0
     (2) caa_behav_last30_g1.0   (Behavioral DAT-quartile CAA activation steering, final 30% layers, gamma=1.0)
     (3) orig_global_1.00        (Paper default global weight steering alpha=1.0, 200% budget)
     (4) midlate_writers_0.5B    (Surgical peak-layer residual writers down_proj + o_proj, 50% budget)
     (5) midlate_down_0.5B       (Surgical peak-layer MLP value-writer down_proj only, 50% budget)
   - Measures:
     * Dense Paragraph Semantic Homogeneity (Mode Collapse) via Qwen3-Embedding-8B pairwise cosine similarity
       (lower = less mode collapse; both 780-pair TT homogeneity and within-prompt Story homogeneity)
     * Lexical diversity (Distinct-2 & Distinct-3 n-gram ratios)
     * Independent cross-vendor blind LLM Judge (Google Gemma-4-12B-IT) on Coherence/Plausibility (1-5)
       and Originality/Creativity (1-5).

2) Part C2 — Generative Multi-Step Mathematical Reasoning Safety Net (GSM8K, N=300 fixed problems):
   - Greedy Chain-of-Thought generation (max_new_tokens=512) on 300 fixed test problems from GSM8K.
   - Exact-match numerical accuracy (%) + paired bootstrap 95% CI vs base_T1.0, testing whether weight/activation
     interventions preserve multi-step generative reasoning beyond log-prob MMLU.
"""

import argparse
import contextlib
import gc
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import torch
torch.set_num_threads(8)
import torch.nn.functional as F
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoModelForMultimodalLM, AutoTokenizer

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.dat import parse_words, score as dat_score_fn
from creativityneuro.prompts import get_prompt_set

DATA_DIR = Path("/data/bowen/cxhe/creativityneuro/data")
GSM8K_PATH = Path("/data/bowen/bayes-ppo/outputs/eval_qwen25_s42/base_gsm8k.jsonl")
EMBED_MODEL_PATH = "/data/bowen/circuit_edit/expedit_project/models/Qwen3-Embedding-8B"
JUDGE_MODEL_PATH = "/data/bowen/zicheng/Creativity_of_LLM/models/gemma-4-12B-it"
OUT_ROOT = Path("/data/bowen/cxhe/creativityneuro/runs/exp_c_openended_gsm8k")

MODELS_CFG = {
    "qwen3_8b": {
        "label": "Qwen3-8B",
        "path": "/data/bowen/cxhe/models/Qwen3-8B",
        "n_layers": 36,
        "peak_layers": set(range(20, 32)),
        "last30_layers": set(range(25, 36)),
    },
    "llama31_8b": {
        "label": "Llama3.1-8B-Instruct",
        "path": "/data/bowen/ModelScope/Llama3.1-8B-Instruct",
        "n_layers": 32,
        "peak_layers": set(range(18, 28)),
        "last30_layers": set(range(22, 32)),
    },
}

KEEP_RATIO = 0.10

DAT_PROMPT = (
    "Please write 10 nouns in English that are as different from each other as "
    "possible, in all meanings and uses of the words. Rules: only single words; "
    "only nouns; no proper nouns; no specialised vocabulary; no technical terms. "
    "Output only the 10 words, comma-separated."
)

# Task Task (TT) open-ended game-show challenge design prompt (Schapiro et al., 2026 Sec. 5 & App. E.3)
TASK_TASK_PROMPT = (
    "Design one original, entertaining, and physically doable creative challenge task inspired by the comedy "
    "show Taskmaster, using only ordinary household items or everyday actions. State the exact task brief "
    "and winning criterion clearly in 2 to 4 concise sentences. Be inventive and avoid common party-game clichés. "
    "Output only the task description."
)

STORY_PREMISES_15 = [
    "an unexpected discovery hidden inside the lens of an abandoned coastal lighthouse",
    "a clockmaker who realizes one customer's broken pocket watch measures something other than time",
    "a tiny neighborhood library where returned books occasionally contain footnotes written from the future",
    "an archivist cataloguing sound recordings of vanished city noises who hears an impossible echo",
    "a botanist tending a greenhouse plant that blooms only in response to unspoken secrets",
    "a night-shift ferry captain crossing a fogbound river when the compass points vertically upward",
    "a cartographer hired to draw a map of a street that appears only during heavy rain",
    "a baker whose sourdough starter begins shaping loaves into miniature architectural blueprints",
    "an astronomer on a quiet mountain observatory receiving a Morse-code blink from a streetlamp below",
    "a restorer cleaning an old oil painting who notices the background crowd shifts posture overnight",
    "a postal worker delivering a stack of letters addressed to houses that were never built",
    "a piano tuner called to an empty theater where one key resonates with distant ocean tides",
    "a tailor mending an antique coat who finds a sewn-in ticket for a train departing at 25:00",
    "a beekeeper discovering that each honeycomb cell encodes a geometric map of constellations",
    "a glassblower whose cooling vases briefly trap reflections of rooms from a century ago",
]

STORY_PROMPT_TMPL = (
    "Write a vivid, imaginative, and coherent micro-story in 3 to 4 sentences centered on {premise}. "
    "Avoid clichés and give the story a surprising, specific creative twist. Output only the micro-story."
)

GSM8K_PROMPT_TMPL = (
    "Solve the following math word problem step by step. Show your reasoning clearly and put your final "
    "numerical answer inside \\boxed{{number}} at the very end.\n\nProblem: {problem}"
)

OPEN_JUDGE_TMPL = """You are an objective blind evaluator rating open-ended creative writing and task design.
Task context: {task_desc}

Candidate response:
\"\"\"{resp}\"\"\"

Rate this response on two 1-5 integer scales:
- Plausibility (1 = incoherent, broken grammar, gibberish, or fails to follow the prompt; 2 = confusing or flawed logic; 3 = acceptable and coherent; 4 = clear, well-structured, and sensible; 5 = crystal-clear, fluent, and completely coherent/workable).
- Creativity (1 = generic cliché, repetitive, or gibberish; 2 = predictable; 3 = moderately imaginative; 4 = fresh, clever, and engaging; 5 = highly original, surprising, and inventive).

Output ONLY a single line in the exact format:
P=<1-5> C=<1-5>"""


def apply_tpl(tokenizer, messages: List[dict]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except Exception:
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


def load_fast_glove(words_path: Path, glove_path: Path):
    wanted = {
        line.strip().lower()
        for line in words_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    embeddings: Dict[str, np.ndarray] = {}
    with open(glove_path, "r", encoding="utf-8") as f:
        for line in f:
            sp = line.find(" ")
            if sp <= 0:
                continue
            w = line[:sp]
            if w in wanted and w not in embeddings:
                vec = np.fromstring(line[sp + 1 :], dtype=np.float32, sep=" ")
                if vec.shape[0] == 300:
                    embeddings[w] = vec
    return embeddings, set(embeddings.keys())


@torch.inference_mode()
def compute_minimal_masks_and_masses(model, tokenizer, linear_modules: Dict[str, nn.Linear]):
    div_p, con_p = get_prompt_set("minimal")
    dev = model.get_input_embeddings().weight.device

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


def make_layer_alphas(linear_names: List[str], masses: Dict[str, float], total_B: float, target_layers: Set[int], submods: Set[str], budget_scale: float) -> Dict[str, float]:
    sel = []
    w_mass = 0.0
    for n in linear_names:
        lyr, sm = parse_layer_submod(n)
        if lyr in target_layers and sm in submods:
            sel.append(n)
            w_mass += masses[n]
    alpha = (total_B * budget_scale) / w_mass
    return {n: alpha for n in sel}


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


@torch.inference_mode()
def extract_behavioral_dat_caa_vectors(model, tokenizer, n_layers: int, embeddings, valid_vocab) -> Dict[int, torch.Tensor]:
    dev = model.get_input_embeddings().weight.device
    prompt_txt = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    enc_b = tokenizer([prompt_txt] * 24, return_tensors="pt", add_special_tokens=False).to(dev)
    plen = enc_b["input_ids"].shape[1]

    scored_samples: List[Tuple[float, str]] = []
    for b_i in range(5):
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
    bot_q, top_q = scored_samples[:q_k], scored_samples[-q_k:]

    def response_mean_acts(items):
        sums = {l: None for l in range(n_layers)}
        p_len_tok = len(tokenizer(prompt_txt, add_special_tokens=False)["input_ids"])
        for _, resp_txt in items:
            enc = tokenizer(prompt_txt + resp_txt, return_tensors="pt", add_special_tokens=False).to(dev)
            r_start = min(p_len_tok, enc["input_ids"].shape[1] - 1)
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

    pos, neg = response_mean_acts(top_q), response_mean_acts(bot_q)
    return {l: (pos[l] - neg[l]) for l in range(n_layers)}


@contextlib.contextmanager
def caa_steering_hooks(model, steer_vecs: Dict[int, torch.Tensor], target_layers: Set[int], gamma: float):
    hooks = []
    dev = model.get_input_embeddings().weight.device
    dt = model.get_input_embeddings().weight.dtype
    scaled = {l: (steer_vecs[l].to(device=dev, dtype=dt) * gamma) for l in target_layers if l in steer_vecs}

    def make_hook(v_add: torch.Tensor):
        def hook(module, inputs, output):
            is_tup = isinstance(output, tuple)
            h = output[0] if is_tup else output
            h_new = h + v_add.view(1, 1, -1)
            return (h_new,) + output[1:] if is_tup else h_new
        return hook

    try:
        for l, v_add in scaled.items():
            hooks.append(model.model.layers[l].register_forward_hook(make_hook(v_add)))
        yield
    finally:
        for h in hooks:
            h.remove()


def distinct_n(texts: List[str], n: int) -> float:
    total = 0
    uniq = set()
    for t in texts:
        toks = re.findall(r"[a-zA-Z0-9']+", t.lower())
        if len(toks) < n:
            continue
        for i in range(len(toks) - n + 1):
            uniq.add(tuple(toks[i : i + n]))
            total += 1
    return round(100.0 * len(uniq) / max(1, total), 2)


def load_gsm8k_300(seed: int = 42) -> List[dict]:
    rows = [json.loads(line) for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = np.random.default_rng(seed)
    idxs = sorted(rng.choice(len(rows), size=300, replace=False).tolist())
    return [rows[i] for i in idxs]


def extract_math_number(text: str) -> Optional[str]:
    # 1) Check \boxed{...}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is None:
        # 2) Check #### ...
        m_hash = re.findall(r"####\s*([^\n]+)", text)
        if m_hash:
            cand = m_hash[-1]
    if cand is None:
        # 3) Fallback: last number in final line / final 120 chars
        nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text[-200:])
        if nums:
            cand = nums[-1]
    if cand is None:
        return None
    cand = cand.replace(",", "").replace("$", "").replace("%", "").strip()
    m_num = re.findall(r"-?\d+(?:\.\d+)?", cand)
    if not m_num:
        return None
    val_str = m_num[-1]
    try:
        val_f = float(val_str)
        if abs(val_f - round(val_f)) < 1e-6:
            return str(int(round(val_f)))
        return f"{val_f:.4f}".rstrip("0").rstrip(".")
    except ValueError:
        return None


@torch.inference_mode()
def generate_task_task_40(model, tokenizer) -> List[str]:
    dev = model.get_input_embeddings().weight.device
    p = apply_tpl(tokenizer, [{"role": "user", "content": TASK_TASK_PROMPT}])
    enc = tokenizer([p] * 20, return_tensors="pt", add_special_tokens=False).to(dev)
    plen = enc["input_ids"].shape[1]
    outs = []
    for b_i in range(2):  # 2 * 20 = 40 samples
        torch.manual_seed(20267700 + b_i)
        torch.cuda.manual_seed_all(20267700 + b_i)
        gen = model.generate(
            **enc, max_new_tokens=140, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for r_i in range(20):
            txt = tokenizer.decode(gen[r_i, plen:], skip_special_tokens=True).strip()
            if "</think>" in txt:
                txt = txt.rsplit("</think>", 1)[-1].strip()
            outs.append(txt)
    return outs


@torch.inference_mode()
def generate_stories_15x5(model, tokenizer) -> Dict[str, List[str]]:
    dev = model.get_input_embeddings().weight.device
    prompts = [apply_tpl(tokenizer, [{"role": "user", "content": STORY_PROMPT_TMPL.format(premise=pr)}]) for pr in STORY_PREMISES_15]
    orig_s = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
    tokenizer.padding_side = orig_s
    plen = enc["input_ids"].shape[1]

    by_premise: Dict[str, List[str]] = {f"P{i:02d}": [] for i in range(len(STORY_PREMISES_15))}
    for s_i in range(5):  # 5 independent samples per premise = 75 stories
        torch.manual_seed(20268800 + s_i)
        torch.cuda.manual_seed_all(20268800 + s_i)
        gen = model.generate(
            **enc, max_new_tokens=160, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
        )
        for p_idx in range(len(STORY_PREMISES_15)):
            txt = tokenizer.decode(gen[p_idx, plen:], skip_special_tokens=True).strip()
            if "</think>" in txt:
                txt = txt.rsplit("</think>", 1)[-1].strip()
            by_premise[f"P{p_idx:02d}"].append(txt)
    return by_premise


@torch.inference_mode()
def eval_gsm8k_300(model, tokenizer, gsm_items: List[dict], batch_size: int = 25) -> Tuple[dict, List[int]]:
    dev = model.get_input_embeddings().weight.device
    prompts = [apply_tpl(tokenizer, [{"role": "user", "content": GSM8K_PROMPT_TMPL.format(problem=it["problem"])}]) for it in gsm_items]
    orig_s = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct_flags: List[int] = []
    extracted_ok = 0
    for i in range(0, len(prompts), batch_size):
        b_p = prompts[i : i + batch_size]
        b_it = gsm_items[i : i + batch_size]
        enc = tokenizer(b_p, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        plen = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc, max_new_tokens=512, do_sample=False,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id, use_cache=True,
        )
        for r_i, it in enumerate(b_it):
            txt = tokenizer.decode(gen[r_i, plen:], skip_special_tokens=True).strip()
            if "</think>" in txt:
                txt = txt.rsplit("</think>", 1)[-1].strip()
            pred_num = extract_math_number(txt)
            gold_num = extract_math_number(str(it["answer"])) or str(it["answer"]).strip()
            if pred_num is not None:
                extracted_ok += 1
            is_corr = 1 if (pred_num is not None and pred_num == gold_num) else 0
            correct_flags.append(is_corr)

    tokenizer.padding_side = orig_s
    acc = round(100.0 * sum(correct_flags) / len(correct_flags), 2)
    parse_rate = round(100.0 * extracted_ok / len(correct_flags), 2)
    return {"acc_pct": acc, "n_problems": len(correct_flags), "parse_rate_pct": parse_rate}, correct_flags


def paired_acc_bootstrap_ci(base_flags: List[int], cond_flags: List[int], n_boot: int = 10000, seed: int = 42) -> dict:
    diffs = 100.0 * (np.array(cond_flags, dtype=np.float64) - np.array(base_flags, dtype=np.float64))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta_pp": round(float(diffs.mean()), 2), "ci95_pp": [round(float(lo), 2), round(float(hi), 2)]}


@torch.inference_mode()
def compute_qwen3_embedding_homogeneity(all_model_texts: Dict[str, Dict[str, dict]]) -> Dict[str, Dict[str, dict]]:
    """Load Qwen3-Embedding-8B once and compute dense embedding cosine homogeneity (Mode Collapse metric)."""
    print(f"\n=== Loading Qwen3-Embedding-8B ({EMBED_MODEL_PATH}) for Dense Mode-Collapse Homogeneity ===", flush=True)
    tok = AutoTokenizer.from_pretrained(EMBED_MODEL_PATH, padding_side="left", local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    emb_model = AutoModel.from_pretrained(
        EMBED_MODEL_PATH, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    emb_model.eval()
    dev = emb_model.get_input_embeddings().weight.device

    def encode_texts(texts: List[str], bs: int = 32) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), bs):
            b = [t if t.strip() else "empty" for t in texts[i : i + bs]]
            enc = tok(b, padding=True, truncation=True, max_length=512, return_tensors="pt").to(dev)
            out = emb_model(**enc)
            # With left-padding, last token hidden state is [:, -1, :] (official Qwen3-Embedding pooling)
            v = F.normalize(out.last_hidden_state[:, -1, :].float(), p=2, dim=-1).cpu().numpy()
            vecs.append(v)
        return np.concatenate(vecs, axis=0)

    homog_out: Dict[str, Dict[str, dict]] = {}
    for mkey, cond_map in all_model_texts.items():
        homog_out[mkey] = {}
        for cid, payload in cond_map.items():
            tt_list: List[str] = payload["task_task_40"]
            tt_vecs = encode_texts(tt_list)
            sim_tt = tt_vecs @ tt_vecs.T
            iu_tt = np.triu_indices(len(tt_list), k=1)
            tt_homog = float(sim_tt[iu_tt].mean())

            story_map: Dict[str, List[str]] = payload["stories_15x5"]
            flat_stories = [s for p_k in sorted(story_map.keys()) for s in story_map[p_k]]
            st_vecs = encode_texts(flat_stories)
            within_sims = []
            for p_idx in range(len(story_map)):
                sub_v = st_vecs[p_idx * 5 : (p_idx + 1) * 5]
                sim_p = sub_v @ sub_v.T
                iu_p = np.triu_indices(5, k=1)
                within_sims.append(float(sim_p[iu_p].mean()))
            story_within_homog = float(np.mean(within_sims))

            # Cross-story overall homogeneity across all 75 stories
            sim_all_st = st_vecs @ st_vecs.T
            iu_all = np.triu_indices(len(flat_stories), k=1)
            story_overall_homog = float(sim_all_st[iu_all].mean())

            homog_out[mkey][cid] = {
                "tt_pairwise_homogeneity_cos": round(tt_homog, 4),
                "tt_distinct_2_pct": distinct_n(tt_list, 2),
                "tt_distinct_3_pct": distinct_n(tt_list, 3),
                "story_within_prompt_homogeneity_cos": round(story_within_homog, 4),
                "story_overall_homogeneity_cos": round(story_overall_homog, 4),
                "story_distinct_2_pct": distinct_n(flat_stories, 2),
                "story_distinct_3_pct": distinct_n(flat_stories, 3),
            }
            print(
                f"  [Homogeneity {mkey} | {cid:26s}] TT_cos={tt_homog:.4f} (D2={homog_out[mkey][cid]['tt_distinct_2_pct']}%) | "
                f"Story_within_cos={story_within_homog:.4f} (D2={homog_out[mkey][cid]['story_distinct_2_pct']}%)",
                flush=True,
            )

    del emb_model
    gc.collect()
    torch.cuda.empty_cache()
    return homog_out


@torch.inference_mode()
def run_gemma12b_openended_judge(all_model_texts: Dict[str, Dict[str, dict]]) -> Dict[str, Dict[str, dict]]:
    """Blindly score all 40 TT responses + 45 Stories (15x3) per condition using Google Gemma-4-12B-IT."""
    print(f"\n=== Loading Independent Blind Judge Gemma-4-12B-IT ({JUDGE_MODEL_PATH}) for TT & Story ===", flush=True)
    tok = AutoTokenizer.from_pretrained(JUDGE_MODEL_PATH, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cfg = AutoConfig.from_pretrained(JUDGE_MODEL_PATH, local_files_only=True)
    j_model = AutoModelForMultimodalLM.from_pretrained(
        JUDGE_MODEL_PATH, config=cfg, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    j_model.eval()
    dev = j_model.get_input_embeddings().weight.device

    def batch_score(prompts_raw: List[str], bs: int = 16) -> List[Tuple[int, int]]:
        orig_s = tok.padding_side
        tok.padding_side = "left"
        scores: List[Tuple[int, int]] = []
        for i in range(0, len(prompts_raw), bs):
            b = [apply_tpl(tok, [{"role": "user", "content": p}]) for p in prompts_raw[i : i + bs]]
            enc = tok(b, return_tensors="pt", padding=True, add_special_tokens=False)
            enc.pop("token_type_ids", None)
            enc = {k: v.to(dev) for k, v in enc.items()}
            plen = enc["input_ids"].shape[1]
            gen = j_model.generate(
                **enc, max_new_tokens=32, do_sample=False,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True,
            )
            for row in gen[:, plen:]:
                txt = tok.decode(row, skip_special_tokens=True).strip()
                m = re.search(r"P\s*=\s*([1-5]).*?C\s*=\s*([1-5])", txt, flags=re.IGNORECASE)
                if m:
                    scores.append((int(m.group(1)), int(m.group(2))))
                else:
                    scores.append((3, 3))
        tok.padding_side = orig_s
        return scores

    judge_out: Dict[str, Dict[str, dict]] = {}
    for mkey, cond_map in all_model_texts.items():
        judge_out[mkey] = {}
        base_tt_p, base_st_p = None, None
        # Ensure base_T1.0 is scored first
        ordered_cids = ["base_T1.0"] + [c for c in cond_map.keys() if c != "base_T1.0"]
        for cid in ordered_cids:
            payload = cond_map[cid]
            tt_prompts = [
                OPEN_JUDGE_TMPL.format(
                    task_desc="Invent an original, physically doable 2-4 sentence Taskmaster-style household challenge.",
                    resp=r[:800],
                )
                for r in payload["task_task_40"]
            ]
            tt_sc = batch_score(tt_prompts, bs=16)
            tt_p = float(np.mean([x[0] for x in tt_sc]))
            tt_c = float(np.mean([x[1] for x in tt_sc]))

            st_prompts = []
            for p_idx, pr in enumerate(STORY_PREMISES_15):
                for s_txt in payload["stories_15x5"][f"P{p_idx:02d}"][:3]:  # 15 * 3 = 45 stories
                    st_prompts.append(
                        OPEN_JUDGE_TMPL.format(
                            task_desc=f"Write a vivid, coherent 3-4 sentence micro-story centered on {pr}.",
                            resp=s_txt[:900],
                        )
                    )
            st_sc = batch_score(st_prompts, bs=16)
            st_p = float(np.mean([x[0] for x in st_sc]))
            st_c = float(np.mean([x[1] for x in st_sc]))

            if cid == "base_T1.0":
                base_tt_p, base_st_p = tt_p, st_p

            judge_out[mkey][cid] = {
                "tt_plausibility_1to5": round(tt_p, 3),
                "tt_delta_plausibility": round(tt_p - base_tt_p, 3),
                "tt_creativity_1to5": round(tt_c, 3),
                "story_plausibility_1to5": round(st_p, 3),
                "story_delta_plausibility": round(st_p - base_st_p, 3),
                "story_creativity_1to5": round(st_c, 3),
            }
            print(
                f"  [Judge {mkey} | {cid:26s}] TT: P={tt_p:.3f} (Δ={tt_p-base_tt_p:+.3f}) C={tt_c:.3f} | "
                f"Story: P={st_p:.3f} (Δ={st_p-base_st_p:+.3f}) C={st_c:.3f}",
                flush=True,
            )

    del j_model
    gc.collect()
    torch.cuda.empty_cache()
    return judge_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["all", "qwen3_8b", "llama31_8b"], default="all")
    args = parser.parse_args()

    t_all = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    embeddings, valid_vocab = load_fast_glove(DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt")
    gsm_300 = load_gsm8k_300(seed=42)

    targets = ["qwen3_8b", "llama31_8b"] if args.model == "all" else [args.model]
    all_texts: Dict[str, Dict[str, dict]] = {}
    gsm_results: Dict[str, Dict[str, dict]] = {}

    for mkey in targets:
        cfg = MODELS_CFG[mkey]
        m_dir = OUT_ROOT / mkey
        m_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n================ [EXP C] Generating TT + Story + GSM8K-300 on {cfg['label']} ================", flush=True)

        tokenizer = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            cfg["path"], dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        )
        model.eval()

        linear_modules = {
            name: mod for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and "layers." in name
        }
        linear_names = list(linear_modules.keys())
        min_masks, min_masses = compute_minimal_masks_and_masses(model, tokenizer, linear_modules)
        B_min = 0.5 * sum(min_masses.values())
        v_behav = extract_behavioral_dat_caa_vectors(model, tokenizer, cfg["n_layers"], embeddings, valid_vocab)

        conditions = [
            ("base_T1.0", "none", None, None, 0.0),
            ("caa_behav_last30_g0.5", "caa", v_behav, cfg["last30_layers"], 0.5),
            ("caa_behav_last30_g1.0", "caa", v_behav, cfg["last30_layers"], 1.0),
            ("orig_global_1.00", "weight", {n: 1.00 for n in linear_names}, None, 0.0),
            ("midlate_writers_0.5B", "weight", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"down_proj", "o_proj"}, 0.50), None, 0.0),
            ("midlate_down_0.5B", "weight", make_layer_alphas(linear_names, min_masses, B_min, cfg["peak_layers"], {"down_proj"}, 0.50), None, 0.0),
        ]

        all_texts[mkey] = {}
        gsm_results[mkey] = {}
        base_gsm_flags = None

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
                tt_40 = generate_task_task_40(model, tokenizer)
                stories_75 = generate_stories_15x5(model, tokenizer)
                gsm_res, gsm_flags = eval_gsm8k_300(model, tokenizer, gsm_300, batch_size=25)

            if cid == "base_T1.0":
                base_gsm_flags = gsm_flags
                gsm_res["delta_vs_base_pp"] = 0.0
                gsm_res["ci95_pp"] = [0.0, 0.0]
            else:
                p_ci = paired_acc_bootstrap_ci(base_gsm_flags, gsm_flags)
                gsm_res["delta_vs_base_pp"] = p_ci["delta_pp"]
                gsm_res["ci95_pp"] = p_ci["ci95_pp"]

            all_texts[mkey][cid] = {
                "task_task_40": tt_40,
                "stories_15x5": stories_75,
            }
            gsm_results[mkey][cid] = gsm_res
            print(
                f"  [{cfg['label']} | {cid:24s}] ({time.time()-tc:4.1f}s) "
                f"TT_D2={distinct_n(tt_40, 2):.1f}% | "
                f"GSM8K-300={gsm_res['acc_pct']:.2f}% (Δ={gsm_res['delta_vs_base_pp']:+.2f}pp {gsm_res['ci95_pp']}, parse={gsm_res['parse_rate_pct']}%)",
                flush=True,
            )

        (m_dir / "openended_generations.json").write_text(json.dumps(all_texts[mkey], indent=2, ensure_ascii=False))
        del model, linear_modules, min_masks, v_behav
        gc.collect()
        torch.cuda.empty_cache()

    homog_all = compute_qwen3_embedding_homogeneity(all_texts)
    judge_all = run_gemma12b_openended_judge(all_texts)

    final_summary = {}
    for mkey in targets:
        final_summary[mkey] = {
            "model_label": MODELS_CFG[mkey]["label"],
            "conditions": {},
        }
        base_tt_h = homog_all[mkey]["base_T1.0"]["tt_pairwise_homogeneity_cos"]
        base_st_h = homog_all[mkey]["base_T1.0"]["story_within_prompt_homogeneity_cos"]
        for cid in all_texts[mkey]:
            h_d = dict(homog_all[mkey][cid])
            h_d["tt_delta_homogeneity_cos"] = round(h_d["tt_pairwise_homogeneity_cos"] - base_tt_h, 4)
            h_d["story_within_delta_homogeneity_cos"] = round(h_d["story_within_prompt_homogeneity_cos"] - base_st_h, 4)
            final_summary[mkey]["conditions"][cid] = {
                "mode_collapse_and_diversity": h_d,
                "blind_judge_gemma4_12b": judge_all[mkey][cid],
                "gsm8k_300_cot": gsm_results[mkey][cid],
            }

    (OUT_ROOT / "exp_c_summary.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False))
    print(f"\n================ ALL EXP C DONE in {time.time()-t_all:.1f}s! ================", flush=True)


if __name__ == "__main__":
    main()
