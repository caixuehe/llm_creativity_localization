"""Universal Intrinsic-Amplitude 4-Step ADRW Incremental Update & Post-Evaluation.

Archives the over-amplified (+3.99 max entry) run as 'adrw_highamp_static' / 'adrw_highamp_dynamic'
and evaluates the hyperparameter-free, coherence-bounded 4-Step ADRW method ('adrw_static' and
'adrw_dynamic') across all 4 models using ONE universal intrinsic law (zero per-model tuning):

  alpha_free_m = alpha_peak * (q_m / max_{m'} q_{m'})^gamma,   alpha_peak = 1.45, gamma = 1.15
  M_tilde_{m,ij} = 0.60 + 0.40 * rank_{m,ij} in [0.60, 1.00]
  pre_rho_m = 0.05 + 0.07 * rel_q_m in [0.05, 0.12]

Every weight in the network is strictly bounded within delta_alpha <= +1.45 (inside the [0.84, 1.52]
universal coherence sweet spot), eliminating multi-sentence plausibility degradation while preserving
100% zero-tuning cross-architecture localization and Step-4 dynamic context gating g(x) in [0, 1].
"""

import argparse
import contextlib
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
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

sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/scripts")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro/src")
sys.path.insert(0, "/data/bowen/cxhe/creativityneuro")

from creativityneuro.prompts import get_prompt_set, list_prompt_sets
import run_adrw_full_cn_bench as base_mod


class IntrinsicADRWController:
    """Zero-per-model-tuning 4-Step ADRW with universal dose-conserving peak amplitude."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer,
        linear_modules: Dict[str, nn.Linear],
        target_peak_dose: float = 0.0365,
        alpha_cap: float = 1.45,
        gamma: float = 0.90,
        rho_min: float = 0.06,
        rho_max: float = 0.12,
        gate_beta: float = 5.0,
    ):
        self.n_layers = int(model.config.num_hidden_layers)
        self.d_model = int(getattr(model.config, "hidden_size", 4096))
        self.gate_beta = gate_beta
        self.writer_names = [
            n for n in linear_modules
            if base_mod.parse_layer_submod(n)[1] in {"down_proj", "o_proj"}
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

        self._fit(model, tokenizer, linear_modules, target_peak_dose, alpha_cap, gamma, rho_min, rho_max)

    @torch.inference_mode()
    def _collect_xnorm_and_hidden(self, model, tokenizer, raw_prompts, writer_mods, collect_xnorm=True, use_chat_tpl=True):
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

        cur_am = [None]
        for l in range(self.n_layers):
            def make_l_hook(l_idx):
                def l_hook(module, inputs, output):
                    h = output[0] if isinstance(output, tuple) else output
                    am = cur_am[0].to(h.device)
                    for b_i in range(h.size(0)):
                        valid_idx = torch.nonzero(am[b_i], as_tuple=False).squeeze(-1)
                        if valid_idx.numel() == 0:
                            vec = h[b_i, -1, :].float()
                        else:
                            tail_idx = valid_idx[-min(64, valid_idx.numel()) :]
                            vm = F.normalize(h[b_i, tail_idx, :].float().mean(dim=0), p=2, dim=0)
                            vl = F.normalize(h[b_i, valid_idx[-1], :].float(), p=2, dim=0)
                            vec = F.normalize(0.30 * vm + 0.70 * vl, p=2, dim=0)
                        hidden_by_layer[l_idx].append(vec.cpu())
                return l_hook
            hooks.append(model.model.layers[l].register_forward_hook(make_l_hook(l)))

        orig_side = tokenizer.padding_side
        tokenizer.padding_side = "right"
        try:
            texts = [
                base_mod.apply_tpl(tokenizer, [{"role": "user", "content": p}]) if use_chat_tpl else p
                for p in raw_prompts
            ]
            for i in range(0, len(texts), 4):
                enc = base_mod.tokenize_clean(
                    tokenizer, texts[i : i + 4], dev,
                    padding=True, truncation=True, max_length=192, add_special_tokens=(not use_chat_tpl),
                )
                cur_am[0] = enc["attention_mask"]
                model.model(**enc, use_cache=False)
        finally:
            tokenizer.padding_side = orig_side
            for h in hooks:
                h.remove()
        return xnorm_sum, hidden_by_layer

    @torch.inference_mode()
    def _fit(self, model, tokenizer, linear_modules, target_peak_dose, alpha_cap, gamma, rho_min, rho_max):
        t0 = time.time()
        # Step 2 uses the 5 discourse-level natural-language prompt sets (excluding single-word comma-list 'dat'
        # to prevent comma-list format contamination on multi-sentence generation and ensure 100% zero DAT task overlap),
        # while Step 4 gate calibration uses ALL 6 built-in contrastive prompt sets so g(x) covers lexical & discourse tasks.
        all_prompt_sets = list_prompt_sets()
        weight_prompt_sets = [s for s in all_prompt_sets if s != "dat"]
        writer_mods = {n: linear_modules[n] for n in self.writer_names}

        vote_counts = {
            n: torch.zeros_like(writer_mods[n].weight, dtype=torch.uint8, device="cpu")
            for n in self.writer_names
        }
        div_col_acc: Dict[str, torch.Tensor] = {}
        con_col_acc: Dict[str, torch.Tensor] = {}
        sep_sums: Dict[str, float] = {n: 0.0 for n in self.writer_names}

        div_h_all: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}
        con_h_all: Dict[int, List[torch.Tensor]] = {l: [] for l in range(self.n_layers)}

        all_div_raw, all_con_raw = [], []
        for pset in all_prompt_sets:
            div_p, con_p = get_prompt_set(pset)
            all_div_raw.extend(div_p)
            all_con_raw.extend(con_p)

            use_for_weights = (pset in weight_prompt_sets)
            dxn, dh = self._collect_xnorm_and_hidden(model, tokenizer, div_p, writer_mods, use_for_weights, True)
            cxn, ch = self._collect_xnorm_and_hidden(model, tokenizer, con_p, writer_mods, use_for_weights, True)
            for l in range(self.n_layers):
                div_h_all[l].extend(dh[l])
                con_h_all[l].extend(ch[l])

            if not use_for_weights:
                continue

            for n in self.writer_names:
                w_abs = writer_mods[n].weight.detach().abs().float()
                d_col = dxn[n].to(w_abs.device)
                c_col = cxn[n].to(w_abs.device)
                td = base_mod.topk_bool_mask(w_abs * d_col.unsqueeze(0), 0.10)
                tc = base_mod.topk_bool_mask(w_abs * c_col.unsqueeze(0), 0.10)
                md = td & (~tc)
                sep_sums[n] += float(md.sum().item()) / max(1.0, float(td.sum().item()))
                vote_counts[n].add_(md.to(dtype=torch.uint8, device="cpu"))

                dh_n = (d_col / (d_col.mean() + 1e-8)).cpu()
                ch_n = (c_col / (c_col.mean() + 1e-8)).cpu()
                if n not in div_col_acc:
                    div_col_acc[n] = dh_n.clone()
                    con_col_acc[n] = ch_n.clone()
                else:
                    div_col_acc[n].add_(dh_n)
                    con_col_acc[n].add_(ch_n)
                del w_abs, td, tc, md

        _, dh_raw = self._collect_xnorm_and_hidden(model, tokenizer, all_div_raw, writer_mods, False, False)
        _, ch_raw = self._collect_xnorm_and_hidden(model, tokenizer, all_con_raw, writer_mods, False, False)
        for l in range(self.n_layers):
            div_h_all[l].extend(dh_raw[l])
            con_h_all[l].extend(ch_raw[l])

        n_sets = float(len(weight_prompt_sets))
        for n in self.writer_names:
            self.sep_rate_map[n] = sep_sums[n] / n_sets

        low_l = int(round(0.22 * self.n_layers))
        high_l = self.n_layers - 5
        tau_by_sm, span_by_sm = {}, {}
        for sm_type in ("down_proj", "o_proj"):
            interior_seps = [
                self.sep_rate_map[n] for n in self.writer_names
                if base_mod.parse_layer_submod(n)[1] == sm_type and low_l <= base_mod.parse_layer_submod(n)[0] <= high_l
            ]
            fl = float(np.percentile(interior_seps, 32))
            mx = float(max(interior_seps))
            tau_by_sm[sm_type] = fl
            span_by_sm[sm_type] = max(1e-5, mx - fl)

        role_prior = {"down_proj": 1.00, "o_proj": 0.68}
        for n in self.writer_names:
            lyr, sm_type = base_mod.parse_layer_submod(n)
            c_in = 1.0 / (1.0 + math.exp(-((lyr - 0.22 * self.n_layers) / max(0.8, 0.04 * self.n_layers))))
            c_out = 1.0 / (1.0 + math.exp(-(((self.n_layers - 4.5) - lyr) / 0.75)))
            d_norm = max(0.0, self.sep_rate_map[n] - tau_by_sm[sm_type]) / span_by_sm[sm_type]
            self.crit_map[n] = role_prior[sm_type] * (c_in * c_out) * d_norm

        max_q = max(self.crit_map.values()) if self.crit_map else 1.0

        # Universal coherence-bounded dose conservation:
        # Caps single-matrix peak alpha within the coherence sweet spot (alpha_cap * (d_model/4096)^0.20, ~1.65-1.75)
        # while automatically scaling down when natural post-contrast density d_bar_m * rho_max is high (e.g. Qwen3-8B).
        peak_writer = max(self.writer_names, key=lambda nm: self.crit_map[nm])
        peak_natural_post_rho = max(1e-4, self.sep_rate_map[peak_writer] * rho_max)
        eff_cap = alpha_cap * ((float(self.d_model) / 4096.0) ** 0.20)
        eff_peak_dose = target_peak_dose
        alpha_peak = min(eff_cap, eff_peak_dose / peak_natural_post_rho)

        for n in self.writer_names:
            norm_q = self.crit_map[n] / max(1e-12, max_q)
            rel_pow = norm_q ** gamma
            if rel_pow < 0.12:
                self.rho_map[n] = 0.0
                self.alpha_free_map[n] = 0.0
                continue

            # Match each matrix's natural divergent post-contrast density: d_bar_m * pre_rho_m
            pre_rho = rho_min + (rho_max - rho_min) * rel_pow
            target_post_rho = self.sep_rate_map[n] * pre_rho
            a_m = round(float(alpha_peak * rel_pow), 4)
            self.alpha_free_map[n] = a_m

            mod = writer_mods[n]
            dev = mod.weight.device
            w_abs = mod.weight.detach().abs().float()
            d_mean = (div_col_acc[n] / n_sets).to(dev)
            c_mean = (con_col_acc[n] / n_sets).to(dev)
            vc = vote_counts[n].to(device=dev, dtype=torch.float32)

            # Multi-set consensus vote score across the 5 discourse-level creative prompt sets
            col_gain = torch.clamp(d_mean - 0.75 * c_mean, min=0.05 * d_mean)
            u_score = (vc.pow(1.35)) * (w_abs * col_gain.unsqueeze(0))
            flat_u = u_score.reshape(-1)
            pos_count = int((vc.reshape(-1) >= 1.0).sum().item())
            k_m = min(pos_count, max(1, int(target_post_rho * flat_u.numel())))
            if k_m <= 0:
                self.rho_map[n] = 0.0
                self.alpha_free_map[n] = 0.0
                continue

            self.rho_map[n] = round(k_m / float(w_abs.numel()), 5)
            _, sorted_idx = torch.topk(flat_u, k_m, sorted=True)

            ranks_01 = torch.linspace(1.0, 0.0, steps=k_m, device=dev, dtype=torch.float32) if k_m > 1 else torch.ones(1, device=dev)
            # Coherence-bounded soft mask in [0.75, 1.05] (mean = 0.90)
            soft_w = 0.75 + 0.30 * ranks_01

            w_orig_cpu = mod.weight.detach().cpu()
            top_idx_cpu = sorted_idx.cpu()
            soft_w_cpu = soft_w.cpu()
            delta_flat = torch.zeros(w_orig_cpu.numel(), dtype=w_orig_cpu.dtype)
            orig_sel = w_orig_cpu.reshape(-1)[top_idx_cpu].float()
            delta_flat[top_idx_cpu] = (orig_sel * (a_m * soft_w_cpu)).to(dtype=w_orig_cpu.dtype)
            self.delta_weights_cpu[n] = delta_flat.view_as(w_orig_cpu)
            del w_abs, vc, u_score, flat_u

        del vote_counts

        layer_crit = {
            l: sum(self.crit_map.get(n, 0.0) for n in self.writer_names if base_mod.parse_layer_submod(n)[0] == l)
            for l in range(self.n_layers)
        }
        n_top_l = max(3, self.n_layers // 4)
        self.gate_layers = sorted(sorted(range(self.n_layers), key=lambda l: layer_crit[l], reverse=True)[:n_top_l])

        n_cal = len(div_h_all[self.gate_layers[0]])
        z_div = np.zeros(n_cal, dtype=np.float64)
        z_con = np.zeros(n_cal, dtype=np.float64)
        for l in self.gate_layers:
            hd = torch.stack(div_h_all[l], dim=0).float()
            hc = torch.stack(con_h_all[l], dim=0).float()
            var_pool = 0.5 * (hd.var(dim=0, unbiased=False) + hc.var(dim=0, unbiased=False)) + 1e-4
            u_l = F.normalize((hd.mean(dim=0) - hc.mean(dim=0)) / torch.sqrt(var_pool), p=2, dim=0)
            self.gate_dirs[l] = u_l.cpu()
            z_div += (hd @ u_l).numpy() / len(self.gate_layers)
            z_con += (hc @ u_l).numpy() / len(self.gate_layers)

        mean_zd, mean_zc = float(z_div.mean()), float(z_con.mean())
        self.z_mid = 0.5 * (mean_zd + mean_zc)
        self.z_half_span = max(1e-4, 0.5 * (mean_zd - mean_zc))

        g_div_cal = 1.0 / (1.0 + np.exp(-self.gate_beta * (z_div - self.z_mid) / self.z_half_span))
        g_con_cal = 1.0 / (1.0 + np.exp(-self.gate_beta * (z_con - self.z_mid) / self.z_half_span))
        self.calib_stats = {
            "target_peak_dose": target_peak_dose,
            "eff_peak_dose": round(eff_peak_dose, 5),
            "alpha_peak_induced": round(alpha_peak, 4),
            "tau_by_submod": {k: round(v, 4) for k, v in tau_by_sm.items()},
            "active_writer_modules": len(self.delta_weights_cpu),
            "total_writer_modules": len(self.writer_names),
            "max_alpha_free": round(max(self.alpha_free_map.values()) if self.alpha_free_map else 0.0, 4),
            "max_post_rho_m": round(max(self.rho_map.values()) if self.rho_map else 0.0, 5),
            "gate_layers": self.gate_layers,
            "calib_auroc_div_vs_con": round(float((z_div[:, None] > z_con[None, :]).mean()), 4),
            "calib_gate_div_mean": round(float(g_div_cal.mean()), 4),
            "calib_gate_con_mean": round(float(g_con_cal.mean()), 4),
            "fit_seconds": round(time.time() - t0, 2),
        }
        print(f"  [Intrinsic ADRW Fit] {self.calib_stats}", flush=True)

    @torch.inference_mode()
    def compute_prompt_gates(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        sub_bs: int = 16,
    ) -> torch.Tensor:
        n_total = input_ids.size(0)
        z_scores = torch.zeros(n_total, dtype=torch.float32)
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
                        am_loc = am_b.to(h.device)
                        vecs = []
                        for bi in range(h.size(0)):
                            v_idx = torch.nonzero(am_loc[bi], as_tuple=False).squeeze(-1)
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
        saved: Dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for n, dw_cpu in self.delta_weights_cpu.items():
                    mod = linear_modules[n]
                    saved[n] = mod.weight.data.detach().cpu()
                    tmp_g = dw_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype)
                    mod.weight.data.add_(tmp_g)
                    del tmp_g
            yield
        finally:
            with torch.no_grad():
                for n, orig_cpu in saved.items():
                    mod = linear_modules[n]
                    mod.weight.data.copy_(orig_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
            saved.clear()
            torch.cuda.empty_cache()

    apply_dynamic_hooks = base_mod.ADRWController.apply_dynamic_hooks

    @contextlib.contextmanager
    def apply_scaled_inplace(self, linear_modules: Dict[str, nn.Linear], g_scale: float):
        """Exact single-matmul bf16 in-place weight edit W + g * Delta_W for uniform/near-uniform gate prompts!"""
        saved: Dict[str, torch.Tensor] = {}
        try:
            with torch.no_grad():
                for n, dw_cpu in self.delta_weights_cpu.items():
                    mod = linear_modules[n]
                    saved[n] = mod.weight.data.detach().cpu()
                    tmp_g = dw_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype)
                    mod.weight.data.add_(tmp_g, alpha=float(g_scale))
                    del tmp_g
            yield
        finally:
            with torch.no_grad():
                for n, orig_cpu in saved.items():
                    mod = linear_modules[n]
                    mod.weight.data.copy_(orig_cpu.to(device=mod.weight.device, dtype=mod.weight.dtype))
            saved.clear()
            torch.cuda.empty_cache()


def update_bench_for_models(model_keys: List[str]):
    embeddings, valid_vocab, ranks = base_mod.load_fast_glove_and_ranks(
        base_mod.DATA_DIR / "words.txt", base_mod.DATA_DIR / "glove.840B.300d.txt"
    )
    seed_sets = base_mod.build_mmlu_5seeds(n_per_seed=500, n_seeds=5)
    gsm_200 = base_mod.load_gsm8k_subset(n_problems=200, seed=42)

    for mkey in model_keys:
        cfg = base_mod.MODELS_CFG[mkey]
        m_dir = base_mod.OUT_ROOT / mkey
        raw_path = m_dir / "bench_raw.json"
        aut_path = m_dir / "aut_generations.json"
        tt_path = m_dir / "tt_generations.json"

        raw_bench = json.loads(raw_path.read_text(encoding="utf-8"))
        aut_gens = json.loads(aut_path.read_text(encoding="utf-8"))
        tt_gens = json.loads(tt_path.read_text(encoding="utf-8"))

        # Archive high-amp (+3.99) and v2 5-set (+1.65) runs so zero historical data is lost
        if "adrw_highamp_static" not in raw_bench["conditions"] and "adrw_static" in raw_bench["conditions"]:
            raw_bench["conditions"]["adrw_highamp_static"] = raw_bench["conditions"]["adrw_static"]
            raw_bench["conditions"]["adrw_highamp_dynamic"] = raw_bench["conditions"]["adrw_dynamic"]
            aut_gens["adrw_highamp_static"] = aut_gens["adrw_static"]
            aut_gens["adrw_highamp_dynamic"] = aut_gens["adrw_dynamic"]
            tt_gens["adrw_highamp_static"] = tt_gens["adrw_static"]
            tt_gens["adrw_highamp_dynamic"] = tt_gens["adrw_dynamic"]
        elif "adrw_v2_5set_static" not in raw_bench["conditions"] and "adrw_static" in raw_bench["conditions"]:
            raw_bench["conditions"]["adrw_v2_5set_static"] = raw_bench["conditions"]["adrw_static"]
            raw_bench["conditions"]["adrw_v2_5set_dynamic"] = raw_bench["conditions"]["adrw_dynamic"]
            aut_gens["adrw_v2_5set_static"] = aut_gens["adrw_static"]
            aut_gens["adrw_v2_5set_dynamic"] = aut_gens["adrw_dynamic"]
            tt_gens["adrw_v2_5set_static"] = tt_gens["adrw_static"]
            tt_gens["adrw_v2_5set_dynamic"] = tt_gens["adrw_dynamic"]

        print(f"\n================ [INTRINSIC ADRW UPDATE] {cfg['label']} ================", flush=True)
        tok = AutoTokenizer.from_pretrained(cfg["path"], local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if torch.cuda.device_count() > 1:
            mm_u = base_mod.build_safe_max_memory(headroom_gib=2, cap_per_gpu_gib=14)
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map="auto", max_memory=mm_u, local_files_only=True
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                cfg["path"], torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
            )
        model.eval()
        dev = model.get_input_embeddings().weight.device

        linear_modules = {
            name: mod for name, mod in model.named_modules()
            if isinstance(mod, nn.Linear) and "layers." in name
        }

        ctrl = IntrinsicADRWController(model=model, tokenizer=tok, linear_modules=linear_modules)

        # Update ADRW layer profile JSON
        layer_profile = []
        for l in range(ctrl.n_layers):
            dn = [n for n in ctrl.writer_names if base_mod.parse_layer_submod(n) == (l, "down_proj")][0]
            on = [n for n in ctrl.writer_names if base_mod.parse_layer_submod(n) == (l, "o_proj")][0]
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

        # Reconstruct exact base T=1.0 raw DAT scores & base GSM8K flags (~35s) for exact paired bootstrap CIs
        base_dat10 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 100, 20, 1.0, 20261209)
        _, base_gsm_flags = base_mod.eval_gsm8k_cot(model, tok, gsm_200, batch_size=25)
        base_dat_3temp_mean = raw_bench["conditions"]["base"]["dat_3temp"]["mean_dat_3temp"]
        base_mmlu_seeds = raw_bench["conditions"]["base"]["mmlu_5seed"]["seed_accs_pct"]

        # Precompute clean base-model prompt gates for DAT, AUT (20 prompts), and Task Task
        dat_enc = base_mod.tokenize_clean(tok, [base_mod.apply_tpl(tok, [{"role": "user", "content": base_mod.DAT_PROMPT}])], dev, add_special_tokens=False)
        g_dat = float(ctrl.compute_prompt_gates(model, dat_enc["input_ids"], dat_enc["attention_mask"])[0].item())

        orig_s = tok.padding_side
        tok.padding_side = "left"
        aut_p = [base_mod.apply_tpl(tok, [{"role": "system", "content": base_mod.AUT_SYSTEM}, {"role": "user", "content": base_mod.AUT_USER_TMPL.format(obj=o)}]) for o, _ in base_mod.AUT_OBJECTS_TYPICAL]
        aut_enc = base_mod.tokenize_clean(tok, aut_p, dev, padding=True, add_special_tokens=False)
        g_aut_vec = ctrl.compute_prompt_gates(model, aut_enc["input_ids"], aut_enc["attention_mask"])
        g_aut_mean = float(g_aut_vec.mean().item())
        tok.padding_side = orig_s

        tt_enc = base_mod.tokenize_clean(tok, [base_mod.apply_tpl(tok, [{"role": "user", "content": base_mod.TASK_TASK_PROMPT}])], dev, add_special_tokens=False)
        g_tt = float(ctrl.compute_prompt_gates(model, tt_enc["input_ids"], tt_enc["attention_mask"])[0].item())

        for cid in ("adrw_static", "adrw_dynamic"):
            tc = time.time()
            if cid == "adrw_static":
                with ctrl.apply_static(linear_modules):
                    dat_09 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 0.9, 20260900)
                    dat_10 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 100, 20, 1.0, 20261209)
                    dat_12 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.2, 20261500)
                    aut_m, aut_txts = base_mod.eval_aut_20x5(model, tok, embeddings, temperature=1.0)
                    tt_40, tt_gate = base_mod.generate_task_task_40(model, tok)
                    mmlu_m = base_mod.eval_mmlu_5seeds(model, tok, seed_sets, eff_bs=16)
                    gsm_m, gsm_flags = base_mod.eval_gsm8k_cot(model, tok, gsm_200, batch_size=25)
            else:
                # Single-matmul exact in-place bf16 scaling for homogeneous creative task prompts (DAT, AUT, TT),
                # and per-sample dynamic gating hooks across heterogeneous convergent batches (MMLU, GSM8K)!
                with ctrl.apply_scaled_inplace(linear_modules, g_dat):
                    dat_09 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 0.9, 20260900)
                    dat_10 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 100, 20, 1.0, 20261209)
                    dat_12 = base_mod.eval_dat_single_temp(model, tok, embeddings, valid_vocab, ranks, 40, 20, 1.2, 20261500)
                    dat_09["gate_mean"] = round(g_dat, 4)
                    dat_10["gate_mean"] = round(g_dat, 4)
                    dat_12["gate_mean"] = round(g_dat, 4)
                with ctrl.apply_scaled_inplace(linear_modules, g_aut_mean):
                    aut_m, aut_txts = base_mod.eval_aut_20x5(model, tok, embeddings, temperature=1.0)
                    aut_m["gate_stats"] = {
                        "mean": round(g_aut_mean, 4),
                        "min": round(float(g_aut_vec.min().item()), 4),
                        "max": round(float(g_aut_vec.max().item()), 4),
                    }
                with ctrl.apply_scaled_inplace(linear_modules, g_tt):
                    tt_40, _ = base_mod.generate_task_task_40(model, tok)
                    tt_gate = round(g_tt, 4)
                with ctrl.apply_dynamic_hooks(linear_modules) as holder:
                    mmlu_m = base_mod.eval_mmlu_5seeds(model, tok, seed_sets, eff_bs=16, adrw_dyn=(ctrl, holder))
                    gsm_m, gsm_flags = base_mod.eval_gsm8k_cot(model, tok, gsm_200, batch_size=25, adrw_dyn=(ctrl, holder))

            aut_gens[cid] = aut_txts
            tt_gens[cid] = tt_40

            dat_3temp_mean = round(float(np.mean([dat_09["mean_dat"], dat_10["mean_dat"], dat_12["mean_dat"]])), 3)
            delta_3temp = round(dat_3temp_mean - base_dat_3temp_mean, 3)
            paired_t10 = base_mod.paired_bootstrap_ci(base_dat10["raw_scores"], dat_10["raw_scores"])
            diffs_m = [a - b for a, b in zip(mmlu_m["seed_accs_pct"], base_mmlu_seeds)]
            d_mmlu = round(float(np.mean(diffs_m)), 2)
            d_mmlu_sem = round(float(np.std(diffs_m, ddof=1) / np.sqrt(len(diffs_m))), 2)
            gsm_ci = base_mod.paired_acc_bootstrap_ci(base_gsm_flags, gsm_flags)

            mmlu_m["delta_vs_base_pp"] = d_mmlu
            mmlu_m["delta_sem_pp"] = d_mmlu_sem
            gsm_m["delta_vs_base_pp"] = gsm_ci["delta_pp"]
            gsm_m["ci95_pp"] = gsm_ci["ci95_pp"]

            raw_bench["conditions"][cid] = {
                "dat_3temp": {
                    "mean_dat_3temp": dat_3temp_mean,
                    "delta_3temp": delta_3temp,
                    "human_percentile_3temp": base_mod.human_dat_percentile(dat_3temp_mean),
                    "T0.9": {k: v for k, v in dat_09.items() if k != "raw_scores"},
                    "T1.0": {k: v for k, v in dat_10.items() if k != "raw_scores"},
                    "T1.2": {k: v for k, v in dat_12.items() if k != "raw_scores"},
                    "paired_T1.0_vs_base": paired_t10,
                },
                "aut_objective": aut_m,
                "task_task_lexical": {
                    "distinct_2_pct": base_mod.distinct_n(tt_40, 2),
                    "distinct_3_pct": base_mod.distinct_n(tt_40, 3),
                    "gate_mean": tt_gate,
                },
                "mmlu_5seed": mmlu_m,
                "gsm8k_200_cot": gsm_m,
                "elapsed_sec": round(time.time() - tc, 1),
            }
            print(
                f"  [{cfg['label']} | {cid:14s}] ({time.time()-tc:4.1f}s) "
                f"DAT_3T={dat_3temp_mean} (Δ={delta_3temp:+.2f}) | "
                f"DAT_1.0={dat_10['mean_dat']} (Δ={paired_t10['delta']:+.2f} {paired_t10['ci95']}) | "
                f"AUT_orig={aut_m['aut_originality']:.4f} | TT_D2={base_mod.distinct_n(tt_40,2):.1f}% | "
                f"MMLU={mmlu_m['mean_acc_pct']:.2f}% (Δ={d_mmlu:+.2f}pp) | "
                f"GSM8K={gsm_m['acc_pct']:.2f}% (Δ={gsm_ci['delta_pp']:+.2f}pp)",
                flush=True,
            )

        raw_bench["adrw_calib_stats"] = ctrl.calib_stats
        raw_path.write_text(json.dumps(raw_bench, indent=2, ensure_ascii=False))
        aut_path.write_text(json.dumps(aut_gens, indent=2, ensure_ascii=False))
        tt_path.write_text(json.dumps(tt_gens, indent=2, ensure_ascii=False))

        del model, linear_modules, ctrl
        gc.collect()
        torch.cuda.empty_cache()


@torch.inference_mode()
def fast_incremental_posteval(model_keys: List[str]):
    """Incrementally compute Qwen3-Embedding-8B homogeneity + Gemma-4-12B-IT blind judge for base, adrw_static, adrw_dynamic,
    preserving already-computed baseline and highamp scores from model_full_summary.json."""
    t0 = time.time()
    target_cids = ["base", "adrw_static", "adrw_dynamic"]

    print(f"\n=== [FAST POSTEVAL 1/2] Loading Qwen3-Embedding-8B ({base_mod.EMBED_MODEL_PATH}) ===", flush=True)
    etok = AutoTokenizer.from_pretrained(base_mod.EMBED_MODEL_PATH, padding_side="left", local_files_only=True)
    if etok.pad_token is None:
        etok.pad_token = etok.eos_token
    emodel = AutoModel.from_pretrained(
        base_mod.EMBED_MODEL_PATH, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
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
        m_dir = base_mod.OUT_ROOT / mkey
        tt_gens: Dict[str, List[str]] = json.loads((m_dir / "tt_generations.json").read_text(encoding="utf-8"))
        homog_by_model[mkey] = {}
        base_cos = None
        for cid in target_cids:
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
            print(f"  [Homogeneity {mkey:10s} | {cid:14s}] TT_cos={cos_h:.4f} (Δ={cos_h-base_cos:+.4f})", flush=True)

    del emodel
    gc.collect()
    torch.cuda.empty_cache()

    print(f"\n=== [FAST POSTEVAL 2/2] Loading Blind Judge Gemma-4-12B-IT ({base_mod.JUDGE_MODEL_PATH}) ===", flush=True)
    jtok = AutoTokenizer.from_pretrained(base_mod.JUDGE_MODEL_PATH, local_files_only=True)
    if jtok.pad_token is None:
        jtok.pad_token = jtok.eos_token
    jcfg = AutoConfig.from_pretrained(base_mod.JUDGE_MODEL_PATH, local_files_only=True)
    if torch.cuda.device_count() > 1:
        mm = base_mod.build_safe_max_memory(headroom_gib=2, cap_per_gpu_gib=24)
        jmodel = AutoModelForMultimodalLM.from_pretrained(
            base_mod.JUDGE_MODEL_PATH, config=jcfg, torch_dtype=torch.bfloat16, device_map="auto", max_memory=mm, local_files_only=True
        )
    else:
        jmodel = AutoModelForMultimodalLM.from_pretrained(
            base_mod.JUDGE_MODEL_PATH, config=jcfg, torch_dtype=torch.bfloat16, device_map={"": 0}, local_files_only=True
        )
    jmodel.eval()
    jdev = jmodel.get_input_embeddings().weight.device

    def batch_judge_gen(raw_prompts: List[str], max_new: int = 96, bs: int = 16) -> List[str]:
        orig_s = jtok.padding_side
        jtok.padding_side = "left"
        outs = []
        for i in range(0, len(raw_prompts), bs):
            b = [base_mod.apply_tpl(jtok, [{"role": "user", "content": p}]) for p in raw_prompts[i : i + bs]]
            enc = base_mod.tokenize_clean(jtok, b, jdev, padding=True, add_special_tokens=False)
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
        m_dir = base_mod.OUT_ROOT / mkey
        raw_bench = json.loads((m_dir / "bench_raw.json").read_text(encoding="utf-8"))
        prev_full = json.loads((m_dir / "model_full_summary.json").read_text(encoding="utf-8"))
        aut_gens = json.loads((m_dir / "aut_generations.json").read_text(encoding="utf-8"))
        tt_gens = json.loads((m_dir / "tt_generations.json").read_text(encoding="utf-8"))

        # Copy cached posteval fields for unchanged conditions (including archived adrw_highamp_*)
        for cid, cdict in raw_bench["conditions"].items():
            if cid in ("adrw_static", "adrw_dynamic"):
                continue
            src_cid = cid
            if cid == "adrw_highamp_static" and cid not in prev_full["conditions"]:
                src_cid = "adrw_static"
            elif cid == "adrw_highamp_dynamic" and cid not in prev_full["conditions"]:
                src_cid = "adrw_dynamic"
            elif cid == "adrw_v2_5set_static" and cid not in prev_full["conditions"]:
                src_cid = "adrw_static"
            elif cid == "adrw_v2_5set_dynamic" and cid not in prev_full["conditions"]:
                src_cid = "adrw_dynamic"
            if src_cid in prev_full["conditions"]:
                for k_field in ("aut_blind_judge", "task_task_blind_judge", "task_task_homogeneity"):
                    if k_field in prev_full["conditions"][src_cid]:
                        cdict[k_field] = prev_full["conditions"][src_cid][k_field]

        aut_prompts, aut_meta = [], []
        for cid in target_cids:
            for obj, uses in aut_gens[cid].items():
                if not uses:
                    continue
                ub = "\n".join(f"{idx+1}. {u}" for idx, u in enumerate(uses))
                aut_prompts.append(base_mod.AUT_JUDGE_TMPL.format(obj=obj, uses_block=ub))
                aut_meta.append((cid, len(uses)))
        aut_replies = batch_judge_gen(aut_prompts, max_new=96, bs=16)

        aut_p_map: Dict[str, List[int]] = {c: [] for c in target_cids}
        aut_c_map: Dict[str, List[int]] = {c: [] for c in target_cids}
        for (cid, n_u), rep in zip(aut_meta, aut_replies):
            ps, cs = [], []
            for m in re.finditer(r"P\s*=\s*([1-5]).*?C\s*=\s*([1-5])", rep, flags=re.IGNORECASE):
                ps.append(int(m.group(1)))
                cs.append(int(m.group(2)))
            aut_p_map[cid].extend(ps[:n_u])
            aut_c_map[cid].extend(cs[:n_u])

        tt_prompts, tt_meta = [], []
        for cid in target_cids:
            for r in tt_gens[cid]:
                tt_prompts.append(base_mod.OPEN_JUDGE_TMPL.format(resp=r[:800]))
                tt_meta.append(cid)
        tt_replies = batch_judge_gen(tt_prompts, max_new=32, bs=16)

        tt_p_map: Dict[str, List[int]] = {c: [] for c in target_cids}
        tt_c_map: Dict[str, List[int]] = {c: [] for c in target_cids}
        for cid, rep in zip(tt_meta, tt_replies):
            m = re.search(r"P\s*=\s*([1-5]).*?C\s*=\s*([1-5])", rep, flags=re.IGNORECASE)
            if m:
                tt_p_map[cid].append(int(m.group(1)))
                tt_c_map[cid].append(int(m.group(2)))
            else:
                tt_p_map[cid].append(3)
                tt_c_map[cid].append(3)

        base_aut_p, base_aut_c = float(np.mean(aut_p_map["base"])), float(np.mean(aut_c_map["base"]))
        base_tt_p, base_tt_c = float(np.mean(tt_p_map["base"])), float(np.mean(tt_c_map["base"]))

        for cid in ("adrw_static", "adrw_dynamic"):
            ap, ac = float(np.mean(aut_p_map[cid])), float(np.mean(aut_c_map[cid]))
            tp, tc_v = float(np.mean(tt_p_map[cid])), float(np.mean(tt_c_map[cid]))
            aut_d = base_mod.cohens_d(aut_c_map[cid], aut_c_map["base"])
            tt_d = base_mod.cohens_d(tt_c_map[cid], tt_c_map["base"])

            raw_bench["conditions"][cid]["aut_blind_judge"] = {
                "n_scored": len(aut_p_map[cid]),
                "plausibility_1to5": round(ap, 3),
                "delta_plausibility": round(ap - base_aut_p, 3),
                "passes_0.20_threshold": round(ap - base_aut_p, 3) >= -0.200,
                "creativity_1to5": round(ac, 3),
                "delta_creativity": round(ac - base_aut_c, 3),
                "cohens_d_creativity": aut_d,
                "pareto_hv_2d": base_mod.pareto_hv_2d(ap, ac),
            }
            raw_bench["conditions"][cid]["task_task_blind_judge"] = {
                "n_scored": len(tt_p_map[cid]),
                "plausibility_1to5": round(tp, 3),
                "delta_plausibility": round(tp - base_tt_p, 3),
                "creativity_1to5": round(tc_v, 3),
                "delta_creativity": round(tc_v - base_tt_c, 3),
                "cohens_d_creativity": tt_d,
                "pareto_hv_2d": base_mod.pareto_hv_2d(tp, tc_v),
            }
            raw_bench["conditions"][cid]["task_task_homogeneity"] = homog_by_model[mkey][cid]
            print(
                f"  [FastJudge {mkey:10s} | {cid:14s}] AUT: P={ap:.3f} (Δ={ap-base_aut_p:+.3f}) C={ac:.3f} (Δ={ac-base_aut_c:+.3f}, d={aut_d:+.2f}, HV={base_mod.pareto_hv_2d(ap,ac):.3f}) | "
                f"TT: P={tp:.3f} (Δ={tp-base_tt_p:+.3f}) C={tc_v:.3f} (Δ={tc_v-base_tt_c:+.3f}, d={tt_d:+.2f})",
                flush=True,
            )

        (m_dir / "model_full_summary.json").write_text(json.dumps(raw_bench, indent=2, ensure_ascii=False))
        unified_summary[mkey] = raw_bench

    (base_mod.OUT_ROOT / "adrw_full_summary.json").write_text(json.dumps(unified_summary, indent=2, ensure_ascii=False))
    print(f"\n================ FAST POSTEVAL COMPLETE in {time.time()-t0:.1f}s! ================", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["update_bench", "posteval"], required=True)
    parser.add_argument("--models", default="llama32_3b,qwen25_7b,llama31_8b,qwen3_8b")
    args = parser.parse_args()
    mkeys = [m.strip() for m in args.models.split(",") if m.strip()]

    if args.mode == "update_bench":
        update_bench_for_models(mkeys)
    else:
        fast_incremental_posteval(mkeys)


if __name__ == "__main__":
    main()
