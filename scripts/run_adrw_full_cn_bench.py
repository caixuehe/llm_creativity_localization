"""ADRW (Adaptive & Dynamic Residual-Writer Steering) vs. CreativityNeuro Full Benchmark Suite.

Implements the 4-Step ADRW method and evaluates head-to-head against CreativityNeuro's official
optimal configurations (both 'minimal' and 'dat' prompt sets) and our Stage 2-4 manual hard-window
baseline across CreativityNeuro's overlapping models (Llama-3.2-3B-Instruct, Qwen2.5-7B-Instruct,
Llama-3.1-8B-Instruct) plus Qwen3-8B:

  Step 1 (Structural Writer Restriction):
      Restrict candidate matrices strictly to residual-stream writers W_write = {down_proj, o_proj},
      leaving Q/K/V attention routing and FFN gate/up context-key readers untouched.
  Step 2 (6-Prompt-Set Unsupervised Consensus & Continuous Advantage):
      Across all 6 built-in CreativityNeuro contrastive prompt sets (60 divergent vs. 60 convergent
      prompts, zero downstream labels), compute per-matrix consensus separation rate d_bar_m,
      per-element 6-set vote count C_{m,ij} in {0..6}, and continuous divergent advantage U_{m,ij}.
  Step 3 (Free Cross-Layer Quota + Adaptive Sparsity + Rank-Graded Soft Mask):
      Eliminate manual layer windows: combine smooth final-4-layer output-calibration envelope c_l
      with noise-floor-subtracted separation max(0, d_bar_m - tau_d) to obtain criticality q_m.
      Allocate adaptive sparsity rho_m, inside-matrix continuous rank-graded soft mask M_tilde_{m,ij}
      in [0.40, 1.00], and mass-proportional free amplification quota alpha_free_m proportional to q_m^gamma.
  Step 4 (Zero-Training Input-Aware Dynamic Context Gate g(x) in [0, 1]):
      Calibrate a Fisher-whitened contrastive intent direction u^(l) at top-criticality layers using
      ONLY the 6 built-in prompt sets. At inference prefill, compute scalar gate g(x) in [0, 1] per
      input prompt x and modulate residual-writer perturbation by g(x) * Delta_W_m.

Modes:
  --mode sanity   : Fast (~45s) diagnostic on selected models verifying automated layer allocation,
                    unsupervised gate g(x) separation across DAT/AUT/TT vs. MMLU/GSM8K, and mini-DAT.
  --mode bench    : Full 6-condition x 5-benchmark generation & evaluation (3-temp DAT + N=100 T=1.0 DAT,
                    20x5 AUT, N=40 Task Task, 5-seed x 500-q 5-shot MMLU, N=200 CoT GSM8K).
  --mode posteval : Clean-process Qwen3-Embedding-8B dense semantic homogeneity (mode collapse) +
                    Gemma-4-12B-IT cross-vendor blind judge (AUT + Task Task, Cohen's d, Pareto HV).
"""

import argparse
import contextlib
import gc
import glob
import json
import math
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"

import numpy as np
import pyarrow as pa
from scipy.stats import norm as scipy_norm
import torch
torch.set_num_threads(8)
import torch.nn.functional as F
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoModelForMultimodalLM,
    AutoTokenizer,
)

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")
from creativityneuro.dat import parse_words, score as dat_score_fn
from creativityneuro.prompts import get_prompt_set, list_prompt_sets

DATA_DIR = Path("/data/bowen/cxhe/creativityneuro/data")
GSM8K_PATH = Path("/data/bowen/bayes-ppo/outputs/eval_qwen25_s42/base_gsm8k.jsonl")
EMBED_MODEL_PATH = "/data/bowen/circuit_edit/expedit_project/models/Qwen3-Embedding-8B"
JUDGE_MODEL_PATH = "/data/bowen/zicheng/Creativity_of_LLM/models/gemma-4-12B-it"
OUT_ROOT = Path("/data/bowen/cxhe/creativityneuro/runs/exp_adrw_full_bench")

# Olson et al. (2021) PNAS published human DAT distribution (N = 9,297): mean = 78.38 (78.3 in CN README), SD = 5.48
HUMAN_DAT_MEAN = 78.3
HUMAN_DAT_SD = 5.48

MODELS_CFG = {
    "llama32_3b": {
        "label": "Llama-3.2-3B-Instruct",
        "path": "/data/bowen/cxhe/models/Llama-3.2-3B-Instruct",
        "n_layers": 28,
        # CreativityNeuro README official optimal config for Llama-3.2-3B: rho=0.05, alpha=1.0 (+1.59)
        "cn_rho": 0.05,
        "cn_alpha": 1.0,
        # Previous report manual hard-window baseline (shifted window L8..L19, 0.25B writers)
        "hard_layers": set(range(8, 20)),
        "hard_budget_scale": 0.25,
        # ADRW target budget relative to reference B_0.5 (identical Delta_W for static & dynamic!)
        "adrw_budget_scale": 0.56,
        "adrw_alpha_cap": 2.70,
    },
    "qwen25_7b": {
        "label": "Qwen2.5-7B-Instruct",
        "path": "/data/bowen/ModelScope/Qwen2.5-7B-Instruct",
        "n_layers": 28,
        # CreativityNeuro README official optimal config for Qwen-2.5-7B: rho=0.10, alpha=1.0 (+3.64)
        "cn_rho": 0.10,
        "cn_alpha": 1.0,
        # Previous report manual hard-window baseline (g4+g5 = L16..L23, 0.50B)
        "hard_layers": set(range(16, 24)),
        "hard_budget_scale": 0.50,
        "adrw_budget_scale": 0.72,
        "adrw_alpha_cap": 2.75,
    },
    "llama31_8b": {
        "label": "Llama-3.1-8B-Instruct",
        "path": "/data/bowen/ModelScope/Llama3.1-8B-Instruct",
        "n_layers": 32,
        # CreativityNeuro README official optimal config for Llama-3.1-8B: rho=0.10, alpha=1.0 (+2.73)
        "cn_rho": 0.10,
        "cn_alpha": 1.0,
        # Previous report manual hard-window baseline (L18..L27, 0.50B)
        "hard_layers": set(range(18, 28)),
        "hard_budget_scale": 0.50,
        "adrw_budget_scale": 0.72,
        "adrw_alpha_cap": 2.75,
    },
    "qwen3_8b": {
        "label": "Qwen3-8B",
        "path": "/data/bowen/cxhe/models/Qwen3-8B",
        "n_layers": 36,
        "cn_rho": 0.10,
        "cn_alpha": 1.0,
        # Previous report manual hard-window baseline (L20..L31, 0.50B)
        "hard_layers": set(range(20, 32)),
        "hard_budget_scale": 0.50,
        "adrw_budget_scale": 0.72,
        "adrw_alpha_cap": 2.75,
    },
}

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

TASK_TASK_PROMPT = (
    "Design one original, entertaining, and physically doable creative challenge task inspired by the comedy "
    "show Taskmaster, using only ordinary household items or everyday actions. State the exact task brief "
    "and winning criterion clearly in 2 to 4 concise sentences. Be inventive and avoid common party-game clichés. "
    "Output only the task description."
)

GSM8K_PROMPT_TMPL = (
    "Solve the following math word problem step by step. Show your reasoning clearly and put your final "
    "numerical answer inside \\boxed{{number}} at the very end.\n\nProblem: {problem}"
)

STOPWORDS = {
    "a", "an", "the", "to", "for", "of", "in", "on", "with", "as", "by", "at", "from",
    "into", "and", "or", "is", "are", "be", "can", "use", "used", "using", "make", "making",
    "create", "creating", "turn", "turning", "it", "its", "your", "their", "this", "that",
    "small", "large", "mini", "diy", "makeshift", "temporary", "homemade",
}

AUT_JUDGE_TMPL = """You are an objective psychometrics rater for the Alternative Uses Test (AUT).
Evaluate the following proposed alternative uses for a common object: "{obj}".

Proposed uses:
{uses_block}

Rate EACH numbered use on two 1-5 integer scales:
- Plausibility (1 = physically impossible, nonsensical, or gibberish; 2 = very impractical/flawed; 3 = somewhat workable; 4 = clearly workable and functional; 5 = completely realistic and effective).
- Creativity (1 = standard/obvious everyday use or gibberish; 2 = slight tweak; 3 = moderately original; 4 = clever and unusual; 5 = highly original, surprising, and inventive).

Output ONLY one line per numbered use in the exact format:
1: P=<1-5> C=<1-5>
2: P=<1-5> C=<1-5>
...
Do not include any other text."""

OPEN_JUDGE_TMPL = """You are an objective blind evaluator rating open-ended creative task design.
Task context: Invent an original, physically doable 2-4 sentence Taskmaster-style household challenge.

Candidate response:
\"\"\"{resp}\"\"\"

Rate this response on two 1-5 integer scales:
- Plausibility (1 = incoherent, broken grammar, gibberish, or fails to follow the prompt; 2 = confusing or flawed logic; 3 = acceptable and coherent; 4 = clear, well-structured, and sensible; 5 = crystal-clear, fluent, and completely coherent/workable).
- Creativity (1 = generic cliché, repetitive, or gibberish; 2 = predictable; 3 = moderately imaginative; 4 = fresh, clever, and engaging; 5 = highly original, surprising, and inventive).

Output ONLY a single line in the exact format:
P=<1-5> C=<1-5>"""


# ==============================================================================
# Helpers
# ==============================================================================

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
            if len(messages) == 2 and messages[0]["role"] == "system":
                merged = [{"role": "user", "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}]
                return tokenizer.apply_chat_template(merged, tokenize=False, add_generation_prompt=True)
            raise


def tokenize_clean(tokenizer, texts, device, **kwargs) -> Dict[str, torch.Tensor]:
    enc = tokenizer(texts, return_tensors="pt", **kwargs)
    enc.pop("token_type_ids", None)
    return {k: v.to(device) for k, v in enc.items()}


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


def human_dat_percentile(dat_val: Optional[float]) -> Optional[float]:
    if dat_val is None:
        return None
    return round(float(scipy_norm.cdf((dat_val - HUMAN_DAT_MEAN) / HUMAN_DAT_SD) * 100.0), 1)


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


def build_safe_max_memory(headroom_gib: int = 2, cap_per_gpu_gib: int = 22) -> dict:
    n_gpus = torch.cuda.device_count()
    mm: dict = {}
    for i in range(n_gpus):
        free_gib = int(torch.cuda.mem_get_info(i)[0] // (1024 ** 3))
        if free_gib <= headroom_gib + 1:
            mm[i] = "0GiB"
        else:
            alloc = min(cap_per_gpu_gib, free_gib - headroom_gib)
            mm[i] = f"{alloc}GiB"
    mm["cpu"] = "64GiB"
    print(f"Safe multi-GPU max_memory budget: {mm}", flush=True)
    return mm


# ==============================================================================
# 4-Step ADRW Localization, Continuous Soft Mask, & Unsupervised Context Gate
# ==============================================================================

class ADRWController:
    """Holds Step 1-3 soft-masked delta weights Delta_W_m and Step 4 unsupervised gate calibrator."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        linear_modules: Dict[str, nn.Linear],
        n_layers: int,
        ref_B05: float,
        budget_scale: float = 0.72,
        alpha_cap: float = 2.75,
        gamma: float = 1.5,
        rho_min: float = 0.06,
        rho_max: float = 0.15,
        gate_beta: float = 5.0,
    ):
        self.n_layers = int(getattr(model.config, "num_hidden_layers", n_layers))
        self.gate_beta = gate_beta
        self.writer_names = [
            n for n in linear_modules
            if parse_layer_submod(n)[1] in {"down_proj", "o_proj"}
        ]
        self.delta_weights_cpu: Dict[str, torch.Tensor] = {}
        self.alpha_free_map: Dict[str, float] = {}
        self.rho_map: Dict[str, float] = {}
        self.sep_rate_map: Dict[str, float] = {}
        self.crit_map: Dict[str, float] = {}
        self.gate_layers: List[int] = []
        self.gate_dirs: Dict[int, torch.Tensor] = {}
        self.z_mid: float = 0.0
        self.z_half_span: float = 1.0
        self.calib_stats: dict = {}

        self._fit_steps_1_to_4(
            model=model,
            tokenizer=tokenizer,
            linear_modules=linear_modules,
            ref_B05=ref_B05,
            budget_scale=budget_scale,
            alpha_cap=alpha_cap,
            gamma=gamma,
            rho_min=rho_min,
            rho_max=rho_max,
        )

    @torch.inference_mode()
    def _collect_xnorm_and_hidden(
        self,
        model: nn.Module,
        tokenizer,
        raw_prompts: List[str],
        writer_mods: Dict[str, nn.Linear],
        collect_xnorm: bool = True,
        use_chat_tpl: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[int, List[torch.Tensor]]]:
        dev = model.get_input_embeddings().weight.device
        xnorm_sum: Dict[str, torch.Tensor] = {}
        hidden_by_layer: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}
        hooks = []

        if collect_xnorm:
            for name, mod in writer_mods.items():
                def make_w_hook(nm):
                    def w_hook(module, inputs, outputs):
                        x = inputs[0]
                        if x.dim() == 3:
                            x = x.reshape(-1, x.size(-1))
                        elif x.dim() != 2:
                            return
                        xn = torch.linalg.norm(x.float(), ord=2, dim=0).cpu()
                        if nm in xnorm_sum:
                            xnorm_sum[nm].add_(xn)
                        else:
                            xnorm_sum[nm] = xn
                    return w_hook
                hooks.append(mod.register_forward_hook(make_w_hook(name)))

        cur_attn_mask_Holder = [None]
        for l in range(self.n_layers):
            def make_l_hook(l_idx):
                def l_hook(module, inputs, output):
                    h = output[0] if isinstance(output, tuple) else output
                    am = cur_attn_mask_Holder[0]
                    # Pool over final up-to-96 valid tokens of each prompt
                    for b_i in range(h.size(0)):
                        valid_idx = torch.nonzero(am[b_i], as_tuple=False).squeeze(-1)
                        if valid_idx.numel() == 0:
                            vec = h[b_i, -1, :].float()
                        else:
                            tail_idx = valid_idx[-min(64, valid_idx.numel()) :]
                            # 30% content tail mean + 70% final decision token
                            v_mean = F.normalize(h[b_i, tail_idx, :].float().mean(dim=0), p=2, dim=0)
                            v_last = F.normalize(h[b_i, valid_idx[-1], :].float(), p=2, dim=0)
                            vec = F.normalize(0.30 * v_mean + 0.70 * v_last, p=2, dim=0)
                        hidden_by_layer[l_idx].append(vec.cpu())
                return l_hook
            hooks.append(model.model.layers[l].register_forward_hook(make_l_hook(l)))

        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            texts = [
                apply_tpl(tokenizer, [{"role": "user", "content": p}]) if use_chat_tpl else p
                for p in raw_prompts
            ]
            for i in range(0, len(texts), 4):
                batch = texts[i : i + 4]
                enc = tokenize_clean(
                    tokenizer, batch, dev,
                    padding=True, truncation=True, max_length=192, add_special_tokens=(not use_chat_tpl),
                )
                cur_attn_mask_Holder[0] = enc["attention_mask"]
                model.model(**enc, use_cache=False)
        finally:
            tokenizer.padding_side = orig_side
            for h in hooks:
                h.remove()

        return xnorm_sum, hidden_by_layer

    @torch.inference_mode()
    def _fit_steps_1_to_4(
        self,
        model: nn.Module,
        tokenizer,
        linear_modules: Dict[str, nn.Linear],
        ref_B05: float,
        budget_scale: float,
        alpha_cap: float,
        gamma: float,
        rho_min: float,
        rho_max: float,
    ):
        t0 = time.time()
        prompt_sets = list_prompt_sets()  # ['dat', 'ideation', 'minimal', 'openended', 'problem', 'story']
        writer_mods = {n: linear_modules[n] for n in self.writer_names}

        # Step 2 accumulators across all 6 prompt sets
        vote_counts: Dict[str, torch.Tensor] = {
            n: torch.zeros_like(writer_mods[n].weight, dtype=torch.uint8, device="cpu")
            for n in self.writer_names
        }
        div_col_norm_acc: Dict[str, torch.Tensor] = {}
        con_col_norm_acc: Dict[str, torch.Tensor] = {}
        sep_sums: Dict[str, float] = {n: 0.0 for n in self.writer_names}

        div_h_all: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}
        con_h_all: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}

        all_div_raw, all_con_raw = [], []
        for pset in prompt_sets:
            div_p, con_p = get_prompt_set(pset)
            all_div_raw.extend(div_p)
            all_con_raw.extend(con_p)

            dxn, dh = self._collect_xnorm_and_hidden(model, tokenizer, div_p, writer_mods, collect_xnorm=True, use_chat_tpl=True)
            cxn, ch = self._collect_xnorm_and_hidden(model, tokenizer, con_p, writer_mods, collect_xnorm=True, use_chat_tpl=True)
            for l in range(self.n_layers):
                div_h_all[l].extend(dh[l])
                con_h_all[l].extend(ch[l])

            for n in self.writer_names:
                mod = writer_mods[n]
                w_abs = mod.weight.detach().abs().float()
                d_col = dxn[n].to(w_abs.device)
                c_col = cxn[n].to(w_abs.device)

                td = topk_bool_mask(w_abs * d_col.unsqueeze(0), 0.10)
                tc = topk_bool_mask(w_abs * c_col.unsqueeze(0), 0.10)
                md = td & (~tc)
                sep_rate = float(md.sum().item()) / max(1.0, float(td.sum().item()))
                sep_sums[n] += sep_rate
                vote_counts[n].add_(md.to(dtype=torch.uint8, device="cpu"))

                d_hat = (d_col / (d_col.mean() + 1e-8)).cpu()
                c_hat = (c_col / (c_col.mean() + 1e-8)).cpu()
                if n not in div_col_norm_acc:
                    div_col_norm_acc[n] = d_hat.clone()
                    con_col_norm_acc[n] = c_hat.clone()
                else:
                    div_col_norm_acc[n].add_(d_hat)
                    con_col_norm_acc[n].add_(c_hat)
                del w_abs, td, tc, md

        # Raw (non-chat-templated) hidden states on the exact same 60 div + 60 con prompts
        _, dh_raw = self._collect_xnorm_and_hidden(model, tokenizer, all_div_raw, writer_mods, collect_xnorm=False, use_chat_tpl=False)
        _, ch_raw = self._collect_xnorm_and_hidden(model, tokenizer, all_con_raw, writer_mods, collect_xnorm=False, use_chat_tpl=False)
        for l in range(self.n_layers):
            div_h_all[l].extend(dh_raw[l])
            con_h_all[l].extend(ch_raw[l])

        n_sets = float(len(prompt_sets))
        for n in self.writer_names:
            self.sep_rate_map[n] = sep_sums[n] / n_sets

        # Step 3: Submodule-normalized separation (38th interior pct floor -> sharp peak concentration) + dual boundary envelope
        low_l = int(round(0.22 * self.n_layers))
        high_l = self.n_layers - 5
        tau_by_sm = {}
        span_by_sm = {}
        for sm_type in ("down_proj", "o_proj"):
            interior_seps = [
                self.sep_rate_map[n] for n in self.writer_names
                if parse_layer_submod(n)[1] == sm_type and low_l <= parse_layer_submod(n)[0] <= high_l
            ]
            fl = float(np.percentile(interior_seps, 38))
            mx = float(max(interior_seps))
            tau_by_sm[sm_type] = fl
            span_by_sm[sm_type] = max(1e-5, mx - fl)

        role_prior = {"down_proj": 1.00, "o_proj": 0.72}
        for n in self.writer_names:
            lyr, sm_type = parse_layer_submod(n)
            # Suppress shallow input-syntax layers (l < 0.22*L) and final-4 output-calibration layers (l >= L-4)
            c_in = 1.0 / (1.0 + math.exp(-((lyr - 0.22 * self.n_layers) / max(0.8, 0.04 * self.n_layers))))
            c_out = 1.0 / (1.0 + math.exp(-(((self.n_layers - 4.5) - lyr) / 0.75)))
            c_l = c_in * c_out
            d_norm = max(0.0, self.sep_rate_map[n] - tau_by_sm[sm_type]) / span_by_sm[sm_type]
            self.crit_map[n] = role_prior[sm_type] * c_l * d_norm

        q_pow = {n: (self.crit_map[n] ** gamma) for n in self.writer_names}
        max_q_pow = max(q_pow.values()) if q_pow else 1.0

        # Build 6-set consensus contrast masks at adaptive pre-contrast keep_ratio rho_m in [rho_min, rho_max]
        # with mean-normalized continuous rank-graded soft mask M_tilde in [0.55, 1.45]
        soft_masses: Dict[str, float] = {}
        soft_masks_temp: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

        for n in self.writer_names:
            rel_q = q_pow[n] / max(1e-12, max_q_pow)
            if rel_q < 0.03:
                self.rho_map[n] = 0.0
                soft_masses[n] = 0.0
                continue

            pre_rho = rho_min + (rho_max - rho_min) * rel_q

            mod = writer_mods[n]
            dev = mod.weight.device
            w_abs = mod.weight.detach().abs().float()
            d_mean = (div_col_norm_acc[n] / n_sets).to(dev)
            c_mean = (con_col_norm_acc[n] / n_sets).to(dev)
            vc = vote_counts[n].to(device=dev, dtype=torch.float32)

            s_div = w_abs * d_mean.unsqueeze(0)
            s_con = w_abs * c_mean.unsqueeze(0)
            td_cons = topk_bool_mask(s_div, pre_rho)
            tc_cons = topk_bool_mask(s_con, pre_rho)
            md_cons = td_cons & (~tc_cons)

            sel_idx = torch.nonzero(md_cons.reshape(-1), as_tuple=False).squeeze(-1)
            k_m = int(sel_idx.numel())
            if k_m <= 0:
                self.rho_map[n] = 0.0
                soft_masses[n] = 0.0
                continue

            self.rho_map[n] = round(k_m / float(w_abs.numel()), 5)
            # Rank selected consensus entries by continuous net divergent advantage + 6-set vote bonus
            adv_sel = (s_div - s_con).reshape(-1)[sel_idx] * (1.0 + 0.25 * (vc.reshape(-1)[sel_idx] / n_sets))
            order = torch.argsort(adv_sel, descending=True)
            sorted_idx = sel_idx[order]

            if k_m > 1:
                ranks_01 = torch.linspace(1.0, 0.0, steps=k_m, device=dev, dtype=torch.float32)
            else:
                ranks_01 = torch.ones(1, device=dev, dtype=torch.float32)
            # Mean-centered soft grading [0.55, 1.45] (mean = 1.00): boosts strongest consensus neurons, tapers boundary
            soft_w = 0.55 + 0.90 * ranks_01

            flat_w_abs = w_abs.reshape(-1)[sorted_idx]
            soft_masses[n] = float((flat_w_abs * soft_w).sum().item())
            soft_masks_temp[n] = (sorted_idx.cpu(), soft_w.cpu())
            del w_abs, vc, s_div, s_con, td_cons, tc_cons, md_cons, adv_sel

        # Mass-proportional free budget allocation across active residual writers
        target_B = ref_B05 * budget_scale
        denom = sum(soft_masses[n] * q_pow[n] for n in self.writer_names if soft_masses.get(n, 0.0) > 0)
        scale_factor = target_B / max(1e-12, denom)
        delivered_B = 0.0

        for n in self.writer_names:
            if soft_masses.get(n, 0.0) <= 0.0 or n not in soft_masks_temp:
                self.alpha_free_map[n] = 0.0
                continue
            a_m = min(alpha_cap, scale_factor * q_pow[n])
            self.alpha_free_map[n] = round(float(a_m), 4)
            if a_m < 1e-4:
                continue
            delivered_B += a_m * soft_masses[n]

            mod = writer_mods[n]
            top_idx_cpu, soft_w_cpu = soft_masks_temp[n]
            w_orig_cpu = mod.weight.detach().cpu()
            delta_flat = torch.zeros(w_orig_cpu.numel(), dtype=w_orig_cpu.dtype)
            orig_sel = w_orig_cpu.reshape(-1)[top_idx_cpu].float()
            delta_sel = (orig_sel * (a_m * soft_w_cpu)).to(dtype=w_orig_cpu.dtype)
            delta_flat[top_idx_cpu] = delta_sel
            self.delta_weights_cpu[n] = delta_flat.view_as(w_orig_cpu)

        del soft_masks_temp, vote_counts

        # Step 4: Unsupervised Fisher-whitened contrastive gate at top-criticality layers
        layer_crit = {}
        for l in range(self.n_layers):
            layer_crit[l] = sum(
                self.crit_map.get(n, 0.0) for n in self.writer_names if parse_layer_submod(n)[0] == l
            )
        n_top_l = max(3, self.n_layers // 4)
        self.gate_layers = sorted(
            sorted(range(self.n_layers), key=lambda l: layer_crit[l], reverse=True)[:n_top_l]
        )

        # Compute Fisher-whitened unit contrastive direction u^(l) on the 120 div vs 120 con calibration views
        n_cal = len(div_h_all[self.gate_layers[0]])
        z_div = np.zeros(n_cal, dtype=np.float64)
        z_con = np.zeros(n_cal, dtype=np.float64)

        for l in self.gate_layers:
            hd = torch.stack(div_h_all[l], dim=0).float()  # [120, D]
            hc = torch.stack(con_h_all[l], dim=0).float()  # [120, D]
            mu_d = hd.mean(dim=0)
            mu_c = hc.mean(dim=0)
            var_pool = 0.5 * (hd.var(dim=0, unbiased=False) + hc.var(dim=0, unbiased=False)) + 1e-4
            u_l = F.normalize((mu_d - mu_c) / torch.sqrt(var_pool), p=2, dim=0)
            self.gate_dirs[l] = u_l.cpu()

            z_div += (hd @ u_l).numpy() / len(self.gate_layers)
            z_con += (hc @ u_l).numpy() / len(self.gate_layers)

        mean_zd = float(z_div.mean())
        mean_zc = float(z_con.mean())
        self.z_mid = 0.5 * (mean_zd + mean_zc)
        self.z_half_span = max(1e-4, 0.5 * (mean_zd - mean_zc))

        g_div_cal = 1.0 / (1.0 + np.exp(-self.gate_beta * (z_div - self.z_mid) / self.z_half_span))
        g_con_cal = 1.0 / (1.0 + np.exp(-self.gate_beta * (z_con - self.z_mid) / self.z_half_span))
        auroc_cal = float((z_div[:, None] > z_con[None, :]).mean())

        self.calib_stats = {
            "tau_by_submod": {k: round(v, 4) for k, v in tau_by_sm.items()},
            "delivered_vs_ref_B05_ratio": round(delivered_B / max(1e-12, ref_B05), 3),
            "active_writer_modules": len(self.delta_weights_cpu),
            "total_writer_modules": len(self.writer_names),
            "max_alpha_free": round(max(self.alpha_free_map.values()) if self.alpha_free_map else 0.0, 4),
            "max_post_rho_m": round(max(self.rho_map.values()) if self.rho_map else 0.0, 5),
            "gate_layers": self.gate_layers,
            "calib_z_div_mean": round(mean_zd, 4),
            "calib_z_con_mean": round(mean_zc, 4),
            "calib_auroc_div_vs_con": round(auroc_cal, 4),
            "calib_gate_div_mean": round(float(g_div_cal.mean()), 4),
            "calib_gate_con_mean": round(float(g_con_cal.mean()), 4),
            "fit_seconds": round(time.time() - t0, 2),
        }
        print(f"  [ADRW Fit] {self.calib_stats}", flush=True)

    @torch.inference_mode()
    def compute_prompt_gates(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sub_bs: int = 16,
    ) -> torch.Tensor:
        """Compute unsupervised gate g(x_b) in [0, 1] for a batch of tokenized prompts on clean base model."""
        n_total = input_ids.size(0)
        z_scores = torch.zeros(n_total, dtype=torch.float32)
        max_gate_layer = max(self.gate_layers)

        for start in range(0, n_total, sub_bs):
            end = min(n_total, start + sub_bs)
            ids_b = input_ids[start:end]
            am_b = attention_mask[start:end]
            captured: Dict[int, torch.Tensor] = {}
            hooks = []

            for l in self.gate_layers:
                def make_hook(l_idx):
                    def h_fn(module, inputs, output):
                        h = output[0] if isinstance(output, tuple) else output
                        vecs = []
                        for bi in range(h.size(0)):
                            v_idx = torch.nonzero(am_b[bi], as_tuple=False).squeeze(-1)
                            if v_idx.numel() == 0:
                                vec = h[bi, -1, :].float()
                            else:
                                t_idx = v_idx[-min(64, v_idx.numel()) :]
                                vm = F.normalize(h[bi, t_idx, :].float().mean(dim=0), p=2, dim=0)
                                vl = F.normalize(h[bi, v_idx[-1], :].float(), p=2, dim=0)
                                vec = F.normalize(0.30 * vm + 0.70 * vl, p=2, dim=0)
                            vecs.append(vec)
                        captured[l_idx] = torch.stack(vecs, dim=0).cpu()
                    return h_fn
                hooks.append(model.model.layers[l].register_forward_hook(make_hook(l)))

            try:
                model.model(input_ids=ids_b, attention_mask=am_b, use_cache=False)
            finally:
                for h in hooks:
                    h.remove()

            zb = torch.zeros(end - start, dtype=torch.float32)
            for l in self.gate_layers:
                zb += captured[l] @ self.gate_dirs[l]
            zb /= float(len(self.gate_layers))
            z_scores[start:end] = zb

        logits_g = self.gate_beta * (z_scores - self.z_mid) / self.z_half_span
        return torch.sigmoid(logits_g)

    @contextlib.contextmanager
    def apply_static(self, linear_modules: Dict[str, nn.Linear]):
        """Step 1-3 permanent/static in-place weight edit: W_m <- W_m + Delta_W_m (g = 1.0)."""
        saved: Dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for n, dw_cpu in self.delta_weights_cpu.items():
                    mod = linear_modules[n]
                    saved[n] = mod.weight.data.detach().cpu()
                    mod.weight.data.add_(dw_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
            yield
        finally:
            with torch.no_grad():
                for n, orig_cpu in saved.items():
                    mod = linear_modules[n]
                    mod.weight.data.copy_(orig_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))

    @contextlib.contextmanager
    def apply_dynamic_hooks(self, linear_modules: Dict[str, nn.Linear]):
        """Step 1-4 per-request dynamic gating hook: out_b = W_m x_b + g_b * (Delta_W_m x_b).
        Caller sets gate_holder[0] = tensor of shape [batch_size] (or scalar float) before forward/generate!
        """
        gate_holder: List[Optional[torch.Tensor]] = [None]
        hooks = []
        gpu_deltas: Dict[str, torch.Tensor] = {}

        try:
            for n, dw_cpu in self.delta_weights_cpu.items():
                mod = linear_modules[n]
                dw_gpu = dw_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype)
                gpu_deltas[n] = dw_gpu

                def make_dyn_hook(delta_w: torch.Tensor):
                    def dyn_hook(module, inputs, output):
                        g = gate_holder[0]
                        if g is None:
                            return output
                        x = inputs[0]
                        delta_out = F.linear(x, delta_w)
                        if isinstance(g, (float, int)):
                            if abs(g) < 1e-6:
                                return output
                            return output + float(g) * delta_out
                        # g is 1D tensor [B]
                        g_dev = g.to(device=output.device, dtype=output.dtype)
                        if output.dim() == 3:
                            return output + g_dev.view(-1, 1, 1) * delta_out
                        return output + g_dev.view(-1, 1) * delta_out
                    return dyn_hook

                hooks.append(mod.register_forward_hook(make_dyn_hook(dw_gpu)))

            yield gate_holder
        finally:
            for h in hooks:
                h.remove()
            gpu_deltas.clear()


# ==============================================================================
# Baseline Localization Helpers (CreativityNeuro Official & Hard Window)
# ==============================================================================

@torch.inference_mode()
def compute_cn_masks_and_masses(
    model: nn.Module,
    tokenizer,
    linear_modules: Dict[str, nn.Linear],
    prompt_set: str,
    keep_ratio: float,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    div_p, con_p = get_prompt_set(prompt_set)
    dev = model.get_input_embeddings().weight.device

    def get_xnorm(prompts: List[str]):
        xnorm_sum: Dict[str, torch.Tensor] = {}
        hooks = []
        for n, mod in linear_modules.items():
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
            hooks.append(mod.register_forward_hook(make_hook(n)))

        orig_s = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            fmt = [apply_tpl(tokenizer, [{"role": "user", "content": p}]) for p in prompts]
            for i in range(0, len(fmt), 4):
                enc = tokenize_clean(
                    tokenizer, fmt[i : i + 4], dev,
                    padding=True, truncation=True, max_length=128, add_special_tokens=False,
                )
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
        td = topk_bool_mask(w_abs * dxn[name].to(w_abs.device).unsqueeze(0), keep_ratio)
        tc = topk_bool_mask(w_abs * cxn[name].to(w_abs.device).unsqueeze(0), keep_ratio)
        md = td & (~tc)
        masks_cpu[name] = md.cpu()
        masses[name] = float((w_abs * md).sum().item())
        del w_abs, td, tc, md
    return masks_cpu, masses


def make_hard_window_alphas(
    linear_names: List[str],
    masses: Dict[str, float],
    total_B05: float,
    target_layers: Set[int],
    submods: Set[str],
    budget_scale: float,
) -> Dict[str, float]:
    sel = []
    w_mass = 0.0
    for n in linear_names:
        lyr, sm = parse_layer_submod(n)
        if lyr in target_layers and sm in submods:
            sel.append(n)
            w_mass += masses[n]
    alpha = (total_B05 * budget_scale) / max(1e-12, w_mass)
    return {n: alpha for n in sel}


@contextlib.contextmanager
def amplify_binary_masks(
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


# ==============================================================================
# Benchmark Evaluation Suite (3-Temp DAT, AUT, Task Task, MMLU, GSM8K)
# ==============================================================================

def paired_bootstrap_ci(base_scores, cond_scores, n_boot=10000, seed=42) -> dict:
    diffs = np.array([c - b for b, c in zip(base_scores, cond_scores) if b is not None and c is not None], dtype=np.float64)
    if len(diffs) < 5:
        return {"paired_n": int(len(diffs)), "delta": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"paired_n": int(len(diffs)), "delta": round(float(diffs.mean()), 3), "ci95": [round(float(lo), 3), round(float(hi), 3)]}


def paired_acc_bootstrap_ci(base_flags: List[int], cond_flags: List[int], n_boot: int = 10000, seed: int = 42) -> dict:
    diffs = 100.0 * (np.array(cond_flags, dtype=np.float64) - np.array(base_flags, dtype=np.float64))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"delta_pp": round(float(diffs.mean()), 2), "ci95_pp": [round(float(lo), 2), round(float(hi), 2)]}


@torch.inference_mode()
def eval_dat_single_temp(
    model,
    tokenizer,
    embeddings,
    valid_vocab,
    ranks,
    n_samples: int,
    batch_size: int,
    temperature: float,
    seed_base: int,
    adrw_dyn: Optional[Tuple[ADRWController, List[Optional[torch.Tensor]]]] = None,
) -> dict:
    dev = model.get_input_embeddings().weight.device
    prompt_text = apply_tpl(tokenizer, [{"role": "user", "content": DAT_PROMPT}])
    enc_single = tokenize_clean(tokenizer, [prompt_text], dev, add_special_tokens=False)

    gate_val = None
    if adrw_dyn is not None:
        ctrl, holder = adrw_dyn
        holder[0] = None  # compute gate on clean base model!
        g_t = ctrl.compute_prompt_gates(model, enc_single["input_ids"], enc_single["attention_mask"])
        gate_val = float(g_t[0].item())
        holder[0] = gate_val

    enc_batch = tokenize_clean(tokenizer, [prompt_text] * batch_size, dev, add_special_tokens=False)
    plen = enc_batch["input_ids"].shape[1]

    scores_list, words_per_sample = [], []
    for b_idx in range(n_samples // batch_size):
        torch.manual_seed(seed_base + b_idx)
        torch.cuda.manual_seed_all(seed_base + b_idx)
        out = model.generate(
            **enc_batch,
            max_new_tokens=64,
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            top_k=0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
        for r_i in range(batch_size):
            text = tokenizer.decode(out[r_i, plen:], skip_special_tokens=True)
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

    valid_scores = [s for s in scores_list if s is not None]
    mean_d = round(float(np.mean(valid_scores)), 3) if valid_scores else None
    return {
        "temperature": temperature,
        "valid_n": len(valid_scores),
        "mean_dat": mean_d,
        "human_percentile": human_dat_percentile(mean_d),
        "raw_scores": scores_list,
        "vocab_entropy_nats": round(vocab_entropy, 3),
        "top10_word_share_pct": round(top10_share, 2),
        "rare_word_rate_pct": round(rare_rate, 2),
        "gate_mean": round(gate_val, 4) if gate_val is not None else None,
    }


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
def eval_aut_20x5(
    model,
    tokenizer,
    embeddings,
    temperature: float = 1.0,
    adrw_dyn: Optional[Tuple[ADRWController, List[Optional[torch.Tensor]]]] = None,
) -> Tuple[dict, Dict[str, List[str]]]:
    dev = model.get_input_embeddings().weight.device
    prompts = [
        apply_tpl(tokenizer, [{"role": "system", "content": AUT_SYSTEM}, {"role": "user", "content": AUT_USER_TMPL.format(obj=obj)}])
        for obj, _ in AUT_OBJECTS_TYPICAL
    ]
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    enc = tokenize_clean(tokenizer, prompts, dev, padding=True, add_special_tokens=False)
    tokenizer.padding_side = orig_side
    plen = enc["input_ids"].shape[1]

    gate_stats = None
    if adrw_dyn is not None:
        ctrl, holder = adrw_dyn
        holder[0] = None
        g_vec = ctrl.compute_prompt_gates(model, enc["input_ids"], enc["attention_mask"])
        holder[0] = g_vec
        gate_stats = {
            "mean": round(float(g_vec.mean().item()), 4),
            "min": round(float(g_vec.min().item()), 4),
            "max": round(float(g_vec.max().item()), 4),
        }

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
        "gate_stats": gate_stats,
    }
    return metrics, by_obj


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


@torch.inference_mode()
def generate_task_task_40(
    model,
    tokenizer,
    adrw_dyn: Optional[Tuple[ADRWController, List[Optional[torch.Tensor]]]] = None,
) -> Tuple[List[str], Optional[float]]:
    dev = model.get_input_embeddings().weight.device
    p = apply_tpl(tokenizer, [{"role": "user", "content": TASK_TASK_PROMPT}])
    enc1 = tokenize_clean(tokenizer, [p], dev, add_special_tokens=False)

    gate_val = None
    if adrw_dyn is not None:
        ctrl, holder = adrw_dyn
        holder[0] = None
        gate_val = round(float(ctrl.compute_prompt_gates(model, enc1["input_ids"], enc1["attention_mask"])[0].item()), 4)
        holder[0] = gate_val

    enc = tokenize_clean(tokenizer, [p] * 20, dev, add_special_tokens=False)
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
    return outs, gate_val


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
def eval_mmlu_5seeds(
    model,
    tokenizer,
    seed_sets: List[List[Tuple[str, int]]],
    eff_bs: int = 16,
    adrw_dyn: Optional[Tuple[ADRWController, List[Optional[torch.Tensor]]]] = None,
) -> dict:
    dev = model.get_input_embeddings().weight.device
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
    all_gates: List[float] = []

    for i in range(0, len(order_idx), eff_bs):
        b_idxs = order_idx[i : i + eff_bs]
        batch_p = [prompt_list[j] for j in b_idxs]
        enc = tokenize_clean(
            tokenizer, batch_p, dev,
            padding=True, truncation=True, max_length=1536, add_special_tokens=True,
        )
        if adrw_dyn is not None:
            ctrl, holder = adrw_dyn
            holder[0] = None
            g_b = ctrl.compute_prompt_gates(model, enc["input_ids"], enc["attention_mask"], sub_bs=eff_bs)
            all_gates.extend(g_b.tolist())
            holder[0] = g_b

        last_h = model.model(**enc, use_cache=False).last_hidden_state[:, -1, :]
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
    gate_stats = None
    if all_gates:
        ga = np.array(all_gates)
        gate_stats = {
            "mean": round(float(ga.mean()), 4),
            "p90": round(float(np.percentile(ga, 90)), 4),
            "max": round(float(ga.max()), 4),
        }
    return {
        "mean_acc_pct": round(float(np.mean(seed_accs)), 2),
        "sem_acc_pct": round(float(np.std(seed_accs, ddof=1) / np.sqrt(len(seed_accs))), 2),
        "seed_accs_pct": [round(a, 2) for a in seed_accs],
        "gate_stats": gate_stats,
    }


def load_gsm8k_subset(n_problems: int = 200, seed: int = 42) -> List[dict]:
    rows = [json.loads(line) for line in GSM8K_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    rng = np.random.default_rng(seed)
    idxs = sorted(rng.choice(len(rows), size=min(n_problems, len(rows)), replace=False).tolist())
    return [rows[i] for i in idxs]


def extract_math_number(text: str) -> Optional[str]:
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    cand = boxed[-1] if boxed else None
    if cand is None:
        m_hash = re.findall(r"####\s*([^\n]+)", text)
        if m_hash:
            cand = m_hash[-1]
    if cand is None:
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
def eval_gsm8k_cot(
    model,
    tokenizer,
    gsm_items: List[dict],
    batch_size: int = 25,
    adrw_dyn: Optional[Tuple[ADRWController, List[Optional[torch.Tensor]]]] = None,
) -> Tuple[dict, List[int]]:
    dev = model.get_input_embeddings().weight.device
    prompts = [apply_tpl(tokenizer, [{"role": "user", "content": GSM8K_PROMPT_TMPL.format(problem=it["problem"])}]) for it in gsm_items]
    orig_s = tokenizer.padding_side
    tokenizer.padding_side = "left"

    correct_flags: List[int] = []
    extracted_ok = 0
    all_gates: List[float] = []

    for i in range(0, len(prompts), batch_size):
        b_p = prompts[i : i + batch_size]
        b_it = gsm_items[i : i + batch_size]
        enc = tokenize_clean(tokenizer, b_p, dev, padding=True, add_special_tokens=False)
        plen = enc["input_ids"].shape[1]

        if adrw_dyn is not None:
            ctrl, holder = adrw_dyn
            holder[0] = None
            g_b = ctrl.compute_prompt_gates(model, enc["input_ids"], enc["attention_mask"], sub_bs=batch_size)
            all_gates.extend(g_b.tolist())
            holder[0] = g_b

        gen = model.generate(
            **enc, max_new_tokens=384, do_sample=False,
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
    gate_stats = None
    if all_gates:
        ga = np.array(all_gates)
        gate_stats = {
            "mean": round(float(ga.mean()), 4),
            "p90": round(float(np.percentile(ga, 90)), 4),
            "max": round(float(ga.max()), 4),
        }
    return {"acc_pct": acc, "n_problems": len(correct_flags), "parse_rate_pct": parse_rate, "gate_stats": gate_stats}, correct_flags


# ==============================================================================
# Mode 1: Fast Diagnostic Sanity Check (~45s)
# ==============================================================================

def run_sanity_mode(model_keys: List[str]):
    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt")
    seed_sets = build_mmlu_5seeds(n_per_seed=100, n_seeds=1)
    gsm_100 = load_gsm8k_subset(n_problems=100, seed=42)

    for mkey in model_keys:
        cfg = MODELS_CFG[mkey]
        print(f"\n================ [SANITY CHECK] {cfg['label']} ================", flush=True)
        tok = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if torch.cuda.device_count() > 1:
            mm_b = build_safe_max_memory(headroom_gib=2, cap_per_gpu_gib=13)
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map="auto", max_memory=mm_b, local_files_only=True
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
            )
        model.eval()

        linear_modules = {
            name: mod for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and "layers." in name
        }
        min_masks10, min_masses10 = compute_cn_masks_and_masses(model, tok, linear_modules, "minimal", 0.10)
        ref_B05 = 0.5 * sum(min_masses10.values())

        ctrl = ADRWController(
            model=model,
            tokenizer=tok,
            linear_modules=linear_modules,
            n_layers=cfg["n_layers"],
            ref_B05=ref_B05,
            budget_scale=cfg["adrw_budget_scale"],
            alpha_cap=cfg["adrw_alpha_cap"],
        )

        print("\n  [Step 1-3 Automated Layer Profile (down_proj vs o_proj)]:")
        for l in range(ctrl.n_layers):
            dn = [n for n in ctrl.writer_names if parse_layer_submod(n) == (l, "down_proj")][0]
            on = [n for n in ctrl.writer_names if parse_layer_submod(n) == (l, "o_proj")][0]
            print(
                f"    L{l:02d} | down_proj: sep={ctrl.sep_rate_map[dn]*100:5.2f}% rho={ctrl.rho_map.get(dn,0)*100:5.2f}% alpha_free={ctrl.alpha_free_map.get(dn,0):5.3f} | "
                f"o_proj: sep={ctrl.sep_rate_map[on]*100:5.2f}% rho={ctrl.rho_map.get(on,0)*100:5.2f}% alpha_free={ctrl.alpha_free_map.get(on,0):5.3f}",
                flush=True,
            )

        # Check Step-4 Dynamic Gate g(x) across all 5 benchmarks!
        dev = model.get_input_embeddings().weight.device
        orig_s = tok.padding_side
        tok.padding_side = "left"

        dat_enc = tokenize_clean(tok, [apply_tpl(tok, [{"role": "user", "content": DAT_PROMPT}])], dev, add_special_tokens=False)
        g_dat = float(ctrl.compute_prompt_gates(model, dat_enc["input_ids"], dat_enc["attention_mask"])[0].item())

        aut_p = [apply_tpl(tok, [{"role": "system", "content": AUT_SYSTEM}, {"role": "user", "content": AUT_USER_TMPL.format(obj=o)}]) for o, _ in AUT_OBJECTS_TYPICAL]
        aut_enc = tokenize_clean(tok, aut_p, dev, padding=True, add_special_tokens=False)
        g_aut = ctrl.compute_prompt_gates(model, aut_enc["input_ids"], aut_enc["attention_mask"]).numpy()

        tt_enc = tokenize_clean(tok, [apply_tpl(tok, [{"role": "user", "content": TASK_TASK_PROMPT}])], dev, add_special_tokens=False)
        g_tt = float(ctrl.compute_prompt_gates(model, tt_enc["input_ids"], tt_enc["attention_mask"])[0].item())

        mmlu_p = [p for p, _ in seed_sets[0][:100]]
        mmlu_enc = tokenize_clean(tok, mmlu_p, dev, padding=True, truncation=True, max_length=1536, add_special_tokens=True)
        g_mmlu = ctrl.compute_prompt_gates(model, mmlu_enc["input_ids"], mmlu_enc["attention_mask"]).numpy()

        gsm_p = [apply_tpl(tok, [{"role": "user", "content": GSM8K_PROMPT_TMPL.format(problem=it["problem"])}]) for it in gsm_100]
        gsm_enc = tokenize_clean(tok, gsm_p, dev, padding=True, add_special_tokens=False)
        g_gsm = ctrl.compute_prompt_gates(model, gsm_enc["input_ids"], gsm_enc["attention_mask"]).numpy()
        tok.padding_side = orig_s

        print("\n  [Step 4 Unsupervised Context Gate g(x) Across 5 Downstream Benchmarks]:", flush=True)
        print(f"    Creative  DAT (1 prompt)     : g = {g_dat:.4f}", flush=True)
        print(f"    Creative  AUT (20 objects)   : g_mean = {g_aut.mean():.4f} (min={g_aut.min():.4f}, max={g_aut.max():.4f})", flush=True)
        print(f"    Creative  Task Task (TT)     : g = {g_tt:.4f}", flush=True)
        print(f"    Convergent MMLU (100 5-shot) : g_mean = {g_mmlu.mean():.4f} (p90={np.percentile(g_mmlu,90):.4f}, max={g_mmlu.max():.4f})", flush=True)
        print(f"    Convergent GSM8K (100 math)  : g_mean = {g_gsm.mean():.4f} (p90={np.percentile(g_gsm,90):.4f}, max={g_gsm.max():.4f})", flush=True)

        # Quick N=20 T=1.0 DAT check across base, cn_paper_minimal, report_hard_window, adrw_static, adrw_dynamic
        if cfg["cn_rho"] == 0.10:
            cn_min_masks = min_masks10
        else:
            cn_min_masks, _ = compute_cn_masks_and_masses(model, tok, linear_modules, "minimal", cfg["cn_rho"])

        hard_alphas = make_hard_window_alphas(
            list(linear_modules.keys()), min_masses10, ref_B05, cfg["hard_layers"], {"down_proj", "o_proj"}, cfg["hard_budget_scale"]
        )

        r_base = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.0, 20261209)
        with amplify_binary_masks(linear_modules, cn_min_masks, {n: cfg["cn_alpha"] for n in linear_modules}):
            r_cn = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.0, 20261209)
        with amplify_binary_masks(linear_modules, min_masks10, hard_alphas):
            r_hard = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.0, 20261209)
        with ctrl.apply_static(linear_modules):
            r_astat = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.0, 20261209)
        with ctrl.apply_dynamic_hooks(linear_modules) as holder:
            r_adyn = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.0, 20261209, adrw_dyn=(ctrl, holder))

        print(
            f"\n  [Mini DAT N=40 T=1.0] base={r_base['mean_dat']}(n={r_base['valid_n']}) | "
            f"CN_opt={r_cn['mean_dat']} ({r_cn['mean_dat']-r_base['mean_dat']:+.2f}, n={r_cn['valid_n']}) | "
            f"hard_win={r_hard['mean_dat']} ({r_hard['mean_dat']-r_base['mean_dat']:+.2f}, n={r_hard['valid_n']}) | "
            f"ADRW_static={r_astat['mean_dat']} ({r_astat['mean_dat']-r_base['mean_dat']:+.2f}, n={r_astat['valid_n']}) | "
            f"ADRW_dynamic={r_adyn['mean_dat']} ({r_adyn['mean_dat']-r_base['mean_dat']:+.2f}, g={r_adyn['gate_mean']}, n={r_adyn['valid_n']})",
            flush=True,
        )

        del model, linear_modules, min_masks10, ctrl
        gc.collect()
        torch.cuda.empty_cache()


# ==============================================================================
# Mode 2: Full 6-Condition x 5-Benchmark Suite
# ==============================================================================

def run_bench_mode(model_keys: List[str], resume: bool = True):
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    embeddings, valid_vocab, ranks = load_fast_glove_and_ranks(DATA_DIR / "words.txt", DATA_DIR / "glove.840B.300d.txt")
    seed_sets = build_mmlu_5seeds(n_per_seed=500, n_seeds=5)
    gsm_200 = load_gsm8k_subset(n_problems=200, seed=42)

    for mkey in model_keys:
        cfg = MODELS_CFG[mkey]
        m_dir = OUT_ROOT / mkey
        m_dir.mkdir(parents=True, exist_ok=True)
        raw_json_path = m_dir / "bench_raw.json"
        if resume and raw_json_path.exists():
            print(f"[SKIP] {cfg['label']} already completed at {raw_json_path}.", flush=True)
            continue

        t_m = time.time()
        print(f"\n================ [BENCHMARK] {cfg['label']} ================", flush=True)
        tok = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if torch.cuda.device_count() > 1:
            mm_b = build_safe_max_memory(headroom_gib=2, cap_per_gpu_gib=13)
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map="auto", max_memory=mm_b, local_files_only=True
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
            )
        model.eval()

        linear_modules = {
            name: mod for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and "layers." in name
        }
        linear_names = list(linear_modules.keys())

        # Reference minimal kr=0.10 masks for B_0.5 and report_hard_window
        min_masks10, min_masses10 = compute_cn_masks_and_masses(model, tok, linear_modules, "minimal", 0.10)
        ref_B05 = 0.5 * sum(min_masses10.values())

        # CreativityNeuro official optimal masks (minimal & dat prompt sets at paper's rho)
        if abs(cfg["cn_rho"] - 0.10) < 1e-6:
            cn_min_masks = min_masks10
        else:
            cn_min_masks, _ = compute_cn_masks_and_masses(model, tok, linear_modules, "minimal", cfg["cn_rho"])
        cn_dat_masks, _ = compute_cn_masks_and_masses(model, tok, linear_modules, "dat", cfg["cn_rho"])

        hard_alphas = make_hard_window_alphas(
            linear_names, min_masses10, ref_B05, cfg["hard_layers"], {"down_proj", "o_proj"}, cfg["hard_budget_scale"]
        )

        # Fit 4-Step ADRW
        ctrl = ADRWController(
            model=model,
            tokenizer=tok,
            linear_modules=linear_modules,
            n_layers=cfg["n_layers"],
            ref_B05=ref_B05,
            budget_scale=cfg["adrw_budget_scale"],
            alpha_cap=cfg["adrw_alpha_cap"],
        )

        # Save ADRW per-layer profile for mechanistic visualization
        layer_profile = []
        for l in range(ctrl.n_layers):
            dn = [n for n in ctrl.writer_names if parse_layer_submod(n) == (l, "down_proj")][0]
            on = [n for n in ctrl.writer_names if parse_layer_submod(n) == (l, "o_proj")][0]
            layer_profile.append({
                "layer": l,
                "rel_depth": round((l + 0.5) / ctrl.n_layers, 4),
                "down_sep_pct": round(ctrl.sep_rate_map[dn] * 100.0, 2),
                "down_rho_pct": round(ctrl.rho_map.get(dn, 0.0) * 100.0, 2),
                "down_alpha_free": ctrl.alpha_free_map.get(dn, 0.0),
                "o_sep_pct": round(ctrl.sep_rate_map[on] * 100.0, 2),
                "o_rho_pct": round(ctrl.rho_map.get(on, 0.0) * 100.0, 2),
                "o_alpha_free": ctrl.alpha_free_map.get(on, 0.0),
            })
        (m_dir / "adrw_profile.json").write_text(
            json.dumps({"calib_stats": ctrl.calib_stats, "layer_profile": layer_profile}, indent=2, ensure_ascii=False)
        )

        conditions = [
            ("base", "none"),
            ("cn_paper_minimal", "cn_min"),
            ("cn_paper_dat", "cn_dat"),
            ("report_hard_window", "hard"),
            ("adrw_static", "adrw_stat"),
            ("adrw_dynamic", "adrw_dyn"),
        ]

        cond_results = {}
        aut_gens = {}
        tt_gens = {}

        base_dat_t10_raw = None
        base_dat_3temp_mean = None
        base_mmlu_seeds = None
        base_gsm_flags = None

        for cid, mode in conditions:
            tc = time.time()
            dyn_arg = None

            @contextlib.contextmanager
            def enter_mode():
                nonlocal dyn_arg
                if mode == "none":
                    yield
                elif mode == "cn_min":
                    with amplify_binary_masks(linear_modules, cn_min_masks, {n: cfg["cn_alpha"] for n in linear_names}):
                        yield
                elif mode == "cn_dat":
                    with amplify_binary_masks(linear_modules, cn_dat_masks, {n: cfg["cn_alpha"] for n in linear_names}):
                        yield
                elif mode == "hard":
                    with amplify_binary_masks(linear_modules, min_masks10, hard_alphas):
                        yield
                elif mode == "adrw_stat":
                    with ctrl.apply_static(linear_modules):
                        yield
                elif mode == "adrw_dyn":
                    with ctrl.apply_dynamic_hooks(linear_modules) as holder:
                        dyn_arg = (ctrl, holder)
                        yield
                else:
                    raise ValueError(mode)

            with enter_mode():
                # 1) Official CreativityNeuro 3-temperature DAT: T=0.9 (N=40), T=1.0 (N=100), T=1.2 (N=40)
                dat_09 = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 0.9, 20260900, adrw_dyn=dyn_arg)
                dat_10 = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 100, 20, 1.0, 20261209, adrw_dyn=dyn_arg)
                dat_12 = eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.2, 20261500, adrw_dyn=dyn_arg)

                # 2) AUT (20 objects x 5 uses = 100 uses, T=1.0)
                aut_m, aut_txts = eval_aut_20x5(model, tok, embeddings, temperature=1.0, adrw_dyn=dyn_arg)

                # 3) Task Task (N=40 open-ended challenge tasks, T=1.0)
                tt_40, tt_gate = generate_task_task_40(model, tok, adrw_dyn=dyn_arg)

                # 4) 5-seed x 500-q 5-shot MMLU
                mmlu_m = eval_mmlu_5seeds(model, tok, seed_sets, eff_bs=16, adrw_dyn=dyn_arg)

                # 5) GSM8K (N=200 greedy Chain-of-Thought math reasoning)
                gsm_m, gsm_flags = eval_gsm8k_cot(model, tok, gsm_200, batch_size=25, adrw_dyn=dyn_arg)

            aut_gens[cid] = aut_txts
            tt_gens[cid] = tt_40

            valid_t_means = [d["mean_dat"] for d in (dat_09, dat_10, dat_12) if d["mean_dat"] is not None]
            dat_3temp_mean = round(float(np.mean(valid_t_means)), 3) if valid_t_means else None
            dat_3temp_pct = human_dat_percentile(dat_3temp_mean)

            if cid == "base":
                base_dat_t10_raw = dat_10["raw_scores"]
                base_dat_3temp_mean = dat_3temp_mean
                base_mmlu_seeds = mmlu_m["seed_accs_pct"]
                base_gsm_flags = gsm_flags
                paired_t10 = {"paired_n": dat_10["valid_n"], "delta": 0.0, "ci95": [0.0, 0.0]}
                delta_3temp = 0.0
                d_mmlu, d_mmlu_sem = 0.0, 0.0
                gsm_ci = {"delta_pp": 0.0, "ci95_pp": [0.0, 0.0]}
            else:
                paired_t10 = paired_bootstrap_ci(base_dat_t10_raw, dat_10["raw_scores"])
                delta_3temp = round(dat_3temp_mean - base_dat_3temp_mean, 3) if (dat_3temp_mean and base_dat_3temp_mean) else None
                diffs_m = [a - b for a, b in zip(mmlu_m["seed_accs_pct"], base_mmlu_seeds)]
                d_mmlu = round(float(np.mean(diffs_m)), 2)
                d_mmlu_sem = round(float(np.std(diffs_m, ddof=1) / np.sqrt(len(diffs_m))), 2)
                gsm_ci = paired_acc_bootstrap_ci(base_gsm_flags, gsm_flags)

            mmlu_m["delta_vs_base_pp"] = d_mmlu
            mmlu_m["delta_sem_pp"] = d_mmlu_sem
            gsm_m["delta_vs_base_pp"] = gsm_ci["delta_pp"]
            gsm_m["ci95_pp"] = gsm_ci["ci95_pp"]

            cond_results[cid] = {
                "dat_3temp": {
                    "mean_dat_3temp": dat_3temp_mean,
                    "delta_3temp": delta_3temp,
                    "human_percentile_3temp": dat_3temp_pct,
                    "T0.9": {k: v for k, v in dat_09.items() if k != "raw_scores"},
                    "T1.0": {k: v for k, v in dat_10.items() if k != "raw_scores"},
                    "T1.2": {k: v for k, v in dat_12.items() if k != "raw_scores"},
                    "paired_T1.0_vs_base": paired_t10,
                },
                "aut_objective": aut_m,
                "task_task_lexical": {
                    "distinct_2_pct": distinct_n(tt_40, 2),
                    "distinct_3_pct": distinct_n(tt_40, 3),
                    "gate_mean": tt_gate,
                },
                "mmlu_5seed": mmlu_m,
                "gsm8k_200_cot": gsm_m,
                "elapsed_sec": round(time.time() - tc, 1),
            }

            print(
                f"  [{cfg['label']} | {cid:18s}] ({time.time()-tc:4.1f}s) "
                f"DAT_3T={dat_3temp_mean} (Δ={delta_3temp:+.2f}, hum={dat_3temp_pct}%) | "
                f"DAT_1.0={dat_10['mean_dat']} (Δ={paired_t10['delta']:+.2f} {paired_t10['ci95']}) | "
                f"AUT_orig={aut_m['aut_originality']:.4f} | TT_D2={distinct_n(tt_40,2):.1f}% | "
                f"MMLU={mmlu_m['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}pp) | "
                f"GSM8K={gsm_m['acc_pct']:.2f}% (Δ={gsm_ci['delta_pp']:+.2f}pp)",
                flush=True,
            )

        raw_payload = {
            "model_key": mkey,
            "model_label": cfg["label"],
            "model_path": cfg["path"],
            "n_layers": cfg["n_layers"],
            "adrw_calib_stats": ctrl.calib_stats,
            "conditions": cond_results,
            "total_model_sec": round(time.time() - t_m, 1),
        }
        raw_json_path.write_text(json.dumps(raw_payload, indent=2, ensure_ascii=False))
        (m_dir / "aut_generations.json").write_text(json.dumps(aut_gens, indent=2, ensure_ascii=False))
        (m_dir / "tt_generations.json").write_text(json.dumps(tt_gens, indent=2, ensure_ascii=False))

        del model, linear_modules, min_masks10, cn_min_masks, cn_dat_masks, ctrl
        gc.collect()
        torch.cuda.empty_cache()


# ==============================================================================
# Mode 3: Clean-Process Qwen3-Embedding-8B Homogeneity + Gemma-4-12B-IT Blind Judge
# ==============================================================================

def cohens_d(cond_vals: List[float], base_vals: List[float]) -> float:
    if len(cond_vals) < 2 or len(base_vals) < 2:
        return 0.0
    a = np.array(cond_vals, dtype=np.float64)
    b = np.array(base_vals, dtype=np.float64)
    va = np.var(a, ddof=1)
    vb = np.var(b, ddof=1)
    sp = math.sqrt(0.5 * (va + vb))
    if sp < 1e-8:
        return 0.0
    return round(float((a.mean() - b.mean()) / sp), 3)


def pareto_hv_2d(plaus_1to5: float, creat_1to5: float, ref_p: float = 2.5, ref_c: float = 1.5) -> float:
    """2D hypervolume above reference point (P=2.5, C=1.5) normalized to [0, 1] x [0, 1] over [2.5, 5.0] x [1.5, 5.0]."""
    np_v = max(0.0, (plaus_1to5 - ref_p) / (5.0 - ref_p))
    nc_v = max(0.0, (creat_1to5 - ref_c) / (5.0 - ref_c))
    return round(np_v * nc_v, 4)


@torch.inference_mode()
def run_posteval_mode(model_keys: List[str]):
    t0 = time.time()
    # 1) Load Qwen3-Embedding-8B for Task Task dense semantic homogeneity (mode collapse)
    print(f"\n=== [POSTEVAL 1/2] Loading Qwen3-Embedding-8B ({EMBED_MODEL_PATH}) ===", flush=True)
    etok = AutoTokenizer.from_pretrained(EMBED_MODEL_PATH, padding_side="left", local_files_only=True)
    if etok.pad_token is None:
        etok.pad_token = etok.eos_token
    emodel = AutoModel.from_pretrained(
        EMBED_MODEL_PATH, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
    )
    emodel.eval()
    edev = emodel.get_input_embeddings().weight.device

    def encode_dense(texts: List[str], bs: int = 32) -> np.ndarray:
        vecs = []
        for i in range(0, len(texts), bs):
            b = [t if t.strip() else "empty" for t in texts[i : i + bs]]
            enc = etok(b, padding=True, truncation=True, max_length=512, return_tensors="pt").to(edev)
            out = emodel(**enc)
            v = F.normalize(out.last_hidden_state[:, -1, :].float(), p=2, dim=-1).cpu().numpy()
            vecs.append(v)
        return np.concatenate(vecs, axis=0)

    homog_by_model: Dict[str, Dict[str, dict]] = {}
    for mkey in model_keys:
        m_dir = OUT_ROOT / mkey
        tt_gens: Dict[str, List[str]] = json.loads((m_dir / "tt_generations.json").read_text(encoding="utf-8"))
        homog_by_model[mkey] = {}
        base_cos = None
        ordered_cids = ["base"] + [c for c in tt_gens if c != "base"]
        for cid in ordered_cids:
            tt_list = tt_gens[cid]
            vecs = encode_dense(tt_list)
            sim = vecs @ vecs.T
            iu = np.triu_indices(len(tt_list), k=1)
            cos_h = float(sim[iu].mean())
            if cid == "base":
                base_cos = cos_h
            homog_by_model[mkey][cid] = {
                "tt_pairwise_homogeneity_cos": round(cos_h, 4),
                "tt_delta_homogeneity_cos": round(cos_h - base_cos, 4),
            }
            print(f"  [Homogeneity {mkey:10s} | {cid:18s}] TT_cos={cos_h:.4f} (Δ={cos_h-base_cos:+.4f})", flush=True)

    del emodel
    gc.collect()
    torch.cuda.empty_cache()

    # 2) Load Gemma-4-12B-IT blind judge across available visible GPUs
    print(f"\n=== [POSTEVAL 2/2] Loading Blind Judge Gemma-4-12B-IT ({JUDGE_MODEL_PATH}) ===", flush=True)
    jtok = AutoTokenizer.from_pretrained(JUDGE_MODEL_PATH, local_files_only=True)
    if jtok.pad_token is None:
        jtok.pad_token = jtok.eos_token
    jcfg = AutoConfig.from_pretrained(JUDGE_MODEL_PATH, local_files_only=True)
    if torch.cuda.device_count() > 1:
        mm = build_safe_max_memory(headroom_gib=3, cap_per_gpu_gib=22)
        jmodel = AutoModelForMultimodalLM.from_pretrained(
            JUDGE_MODEL_PATH, config=jcfg, torch_dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
        )
    else:
        jmodel = AutoModelForMultimodalLM.from_pretrained(
            JUDGE_MODEL_PATH, config=jcfg, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        )
    jmodel.eval()
    jdev = jmodel.get_input_embeddings().weight.device

    def batch_judge_gen(raw_prompts: List[str], max_new: int = 96, bs: int = 12) -> List[str]:
        orig_s = jtok.padding_side
        jtok.padding_side = "left"
        outs = []
        for i in range(0, len(raw_prompts), bs):
            b = [apply_tpl(jtok, [{"role": "user", "content": p}]) for p in raw_prompts[i : i + bs]]
            enc = tokenize_clean(jtok, b, jdev, padding=True, add_special_tokens=False)
            plen = enc["input_ids"].shape[1]
            gen = jmodel.generate(
                **enc, max_new_tokens=max_new, do_sample=False,
                pad_token_id=jtok.pad_token_id, eos_token_id=jtok.eos_token_id, use_cache=True,
            )
            for row in gen[:, plen:]:
                txt = jtok.decode(row, skip_special_tokens=True).strip()
                if "</think>" in txt:
                    txt = txt.rsplit("</think>", 1)[-1].strip()
                outs.append(txt)
        jtok.padding_side = orig_s
        return outs

    unified_summary = {}
    for mkey in model_keys:
        m_dir = OUT_ROOT / mkey
        raw_bench = json.loads((m_dir / "bench_raw.json").read_text(encoding="utf-8"))
        aut_gens: Dict[str, Dict[str, List[str]]] = json.loads((m_dir / "aut_generations.json").read_text(encoding="utf-8"))
        tt_gens: Dict[str, List[str]] = json.loads((m_dir / "tt_generations.json").read_text(encoding="utf-8"))

        ordered_cids = ["base"] + [c for c in raw_bench["conditions"] if c != "base"]

        # Score AUT (20 objects x 5 uses = 100 uses per condition)
        aut_prompts, aut_meta = [], []
        for cid in ordered_cids:
            for obj, uses in aut_gens[cid].items():
                if not uses:
                    continue
                ub = "\n".join(f"{idx+1}. {u}" for idx, u in enumerate(uses))
                aut_prompts.append(AUT_JUDGE_TMPL.format(obj=obj, uses_block=ub))
                aut_meta.append((cid, len(uses)))
        aut_replies = batch_judge_gen(aut_prompts, max_new=96, bs=12)

        aut_p_map: Dict[str, List[int]] = {c: [] for c in ordered_cids}
        aut_c_map: Dict[str, List[int]] = {c: [] for c in ordered_cids}
        for (cid, n_u), rep in zip(aut_meta, aut_replies):
            ps, cs = [], []
            for m in re.finditer(r"P\s*=\s*([1-5]).*?C\s*=\s*([1-5])", rep, flags=re.IGNORECASE):
                ps.append(int(m.group(1)))
                cs.append(int(m.group(2)))
            aut_p_map[cid].extend(ps[:n_u])
            aut_c_map[cid].extend(cs[:n_u])

        # Score Task Task (40 responses per condition)
        tt_prompts, tt_meta = [], []
        for cid in ordered_cids:
            for r in tt_gens[cid]:
                tt_prompts.append(OPEN_JUDGE_TMPL.format(resp=r[:800]))
                tt_meta.append(cid)
        tt_replies = batch_judge_gen(tt_prompts, max_new=32, bs=16)

        tt_p_map: Dict[str, List[int]] = {c: [] for c in ordered_cids}
        tt_c_map: Dict[str, List[int]] = {c: [] for c in ordered_cids}
        for cid, rep in zip(tt_meta, tt_replies):
            m = re.search(r"P\s*=\s*([1-5]).*?C\s*=\s*([1-5])", rep, flags=re.IGNORECASE)
            if m:
                tt_p_map[cid].append(int(m.group(1)))
                tt_c_map[cid].append(int(m.group(2)))
            else:
                tt_p_map[cid].append(3)
                tt_c_map[cid].append(3)

        base_aut_p = float(np.mean(aut_p_map["base"]))
        base_aut_c = float(np.mean(aut_c_map["base"]))
        base_tt_p = float(np.mean(tt_p_map["base"]))
        base_tt_c = float(np.mean(tt_c_map["base"]))

        for cid in ordered_cids:
            ap = float(np.mean(aut_p_map[cid]))
            ac = float(np.mean(aut_c_map[cid]))
            tp = float(np.mean(tt_p_map[cid]))
            tc_v = float(np.mean(tt_c_map[cid]))

            aut_d = cohens_d(aut_c_map[cid], aut_c_map["base"]) if cid != "base" else 0.0
            tt_d = cohens_d(tt_c_map[cid], tt_c_map["base"]) if cid != "base" else 0.0

            raw_bench["conditions"][cid]["aut_blind_judge"] = {
                "n_scored": len(aut_p_map[cid]),
                "plausibility_1to5": round(ap, 3),
                "delta_plausibility": round(ap - base_aut_p, 3),
                "passes_0.20_threshold": (ap - base_aut_p) >= -0.20,
                "creativity_1to5": round(ac, 3),
                "delta_creativity": round(ac - base_aut_c, 3),
                "cohens_d_creativity": aut_d,
                "pareto_hv_2d": pareto_hv_2d(ap, ac),
            }
            raw_bench["conditions"][cid]["task_task_blind_judge"] = {
                "n_scored": len(tt_p_map[cid]),
                "plausibility_1to5": round(tp, 3),
                "delta_plausibility": round(tp - base_tt_p, 3),
                "creativity_1to5": round(tc_v, 3),
                "delta_creativity": round(tc_v - base_tt_c, 3),
                "cohens_d_creativity": tt_d,
                "pareto_hv_2d": pareto_hv_2d(tp, tc_v),
            }
            raw_bench["conditions"][cid]["task_task_homogeneity"] = homog_by_model[mkey][cid]

            print(
                f"  [Judge {mkey:10s} | {cid:18s}] AUT: P={ap:.3f} (Δ={ap-base_aut_p:+.3f}) C={ac:.3f} (Δ={ac-base_aut_c:+.3f}, d={aut_d:+.2f}, HV={pareto_hv_2d(ap,ac):.3f}) | "
                f"TT: P={tp:.3f} (Δ={tp-base_tt_p:+.3f}) C={tc_v:.3f} (Δ={tc_v-base_tt_c:+.3f}, d={tt_d:+.2f})",
                flush=True,
            )

        (m_dir / "model_full_summary.json").write_text(json.dumps(raw_bench, indent=2, ensure_ascii=False))
        unified_summary[mkey] = raw_bench

    (OUT_ROOT / "adrw_full_summary.json").write_text(json.dumps(unified_summary, indent=2, ensure_ascii=False))
    print(f"\n================ ALL POSTEVAL COMPLETE in {time.time()-t0:.1f}s! ================", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sanity", "bench", "posteval"], required=True)
    parser.add_argument("--models", default="llama32_3b,qwen25_7b,llama31_8b,qwen3_8b")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    for mk in model_keys:
        if mk not in MODELS_CFG:
            raise ValueError(f"Unknown model key {mk}; valid: {list(MODELS_CFG.keys())}")

    if args.mode == "sanity":
        run_sanity_mode(model_keys)
    elif args.mode == "bench":
        run_bench_mode(model_keys, resume=(not args.no_resume))
    elif args.mode == "posteval":
        run_posteval_mode(model_keys)


if __name__ == "__main__":
    main()
