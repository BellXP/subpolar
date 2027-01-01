#!/usr/bin/env python3
"""Mechanistic and systems probes for SubPolar.

Measures and writes a JSON summary covering selectable probes (--probes):
  (a) spectrum       : Exact FP32 gradient singular-value spectra (erank/d_min, srank/d_min, E_8, E_64):
                       1. Qwen3-150M FineWeb-Edu pretraining (steps 0, 500; 3 batches each)
                       2. Qwen3-4B-Base OpenThoughts SFT (4 accumulated steps)
                       3. Qwen3-4B-Base DAPO-Math-17k Dr.GRPO RLVR (4 non-degenerate steps)
  (b) counterfactual : 3-factor VRAM counterfactual probe (L=2048, micro_bs=1, chunked_ce=1, gc=1):
                       Qwen3-8B-Base & Qwen3-14B-Base across {adamw8bit, muon8bit, apollo_r64}
                       with embed_opt=adafactor_nolr + LayerwiseStepController(mode=1).
  (c) lora_drift     : Real 15-step DAPO-Math-17k GRPO update for All-Linear LoRA r=16 and r=64 (lr=1e-5),
                       measuring exact FP32->BF16 merge forward KL and importance-ratio drift on real rollouts.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

REPO_ROOT = Path(__file__).resolve().parents[2]
PRETRAIN_DIR = REPO_ROOT / "examples" / "pretrain"
SFT_DIR = REPO_ROOT / "examples" / "sft"
RL_DIR = REPO_ROOT / "examples" / "rl"
for _p in (REPO_ROOT, PRETRAIN_DIR, SFT_DIR, RL_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

ENERGY_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
QWEN3_150M_CFG = str(PRETRAIN_DIR / "configs" / "qwen3_150m.json")


def _resolve_model(explicit: str, name: str, model_root: str | None, *, from_config: bool = False) -> str:
    if model_root:
        root = Path(model_root)
        candidates = [root / f"{name}-config", root / name] if from_config else [root / name]
        for cand in candidates:
            if cand.exists():
                return str(cand)
    return explicit


def _query_gpu_snapshot(gpu_idx: int) -> Dict[str, Any]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
                "-i",
                str(gpu_idx),
            ],
            text=True,
            timeout=15,
        ).strip()
        parts = [p.strip() for p in out.split(",")]
        return {
            "index": int(parts[0]),
            "name": parts[1],
            "memory_used_mib": int(parts[2]),
            "memory_free_mib": int(parts[3]),
            "memory_total_mib": int(parts[4]),
            "utilization_gpu_pct": int(parts[5]),
        }
    except Exception as exc:
        return {"error": str(exc)}


def _resolve_cuda_device(gpu_idx: int) -> Any:
    import torch

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        return torch.device("cuda:0")
    torch.cuda.set_device(gpu_idx)
    return torch.device(f"cuda:{gpu_idx}")


def _cleanup_cuda() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def analyze_probe_gradients(probes: Dict[str, Any]) -> Dict[str, Any]:
    """Compute exact FP32 SVD spectrum summary over the canonical probe gradients."""
    import torch
    from drift_tracker import compute_sv_metrics

    with torch.no_grad():
        per_probe: Dict[str, Any] = {}
        eranks: List[float] = []
        erank_ratios: List[float] = []
        sranks: List[float] = []
        srank_ratios: List[float] = []
        energy_means: Dict[str, List[float]] = {f"E_{k}": [] for k in ENERGY_KS}

        for name, mod in probes.items():
            w = mod.weight
            if w.grad is None:
                continue
            g = w.grad.detach().float()
            sv = torch.linalg.svdvals(g)
            d_min = int(min(g.shape))
            m = compute_sv_metrics(sv)
            tot_sq = sv.square().sum().clamp_min(1e-30)
            cum_sq = torch.cumsum(sv.square(), dim=0)
            e_map: Dict[str, float] = {}
            for k in ENERGY_KS:
                idx = min(k, int(sv.numel())) - 1
                val = float((cum_sq[idx] / tot_sq).item()) if idx >= 0 else 0.0
                e_map[f"E_{k}"] = round(val, 6)
                energy_means[f"E_{k}"].append(val)

            sv_rel = (sv / sv[0].clamp_min(1e-30))[:64].detach().cpu().tolist()
            er_ratio = m["erank"] / max(1, d_min)
            sr_ratio = m["srank"] / max(1, d_min)
            eranks.append(m["erank"])
            erank_ratios.append(er_ratio)
            sranks.append(m["srank"])
            srank_ratios.append(sr_ratio)
            per_probe[name] = {
                "shape": list(g.shape),
                "d_min": d_min,
                "frob": round(m["frob"], 6),
                "spec": round(m["spec"], 6),
                "erank": round(m["erank"], 4),
                "erank_over_dmin": round(er_ratio, 6),
                "srank": round(m["srank"], 4),
                "srank_over_dmin": round(sr_ratio, 6),
                "energy": e_map,
                "top64_sv_rel": [round(float(x), 6) for x in sv_rel],
            }
            del g, sv, cum_sq

        n = max(1, len(per_probe))
        return {
            "num_probes": len(per_probe),
            "mean_erank": round(sum(eranks) / n, 4),
            "mean_erank_over_dmin": round(sum(erank_ratios) / n, 6),
            "mean_srank": round(sum(sranks) / n, 4),
            "mean_srank_over_dmin": round(sum(srank_ratios) / n, 6),
            "mean_energy": {k: round(sum(vs) / max(1, len(vs)), 6) for k, vs in energy_means.items()},
            "per_probe": per_probe,
        }


def _aggregate_step_spectra(steps: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not steps:
        return {}
    n = len(steps)
    mean_energy = {
        f"E_{k}": round(sum(s["mean_energy"][f"E_{k}"] for s in steps) / n, 6)
        for k in ENERGY_KS
    }
    return {
        "num_steps": n,
        "mean_erank": round(sum(s["mean_erank"] for s in steps) / n, 4),
        "mean_erank_over_dmin": round(sum(s["mean_erank_over_dmin"] for s in steps) / n, 6),
        "mean_srank": round(sum(s["mean_srank"] for s in steps) / n, 4),
        "mean_srank_over_dmin": round(sum(s["mean_srank_over_dmin"] for s in steps) / n, 6),
        "E_8": mean_energy["E_8"],
        "E_64": mean_energy["E_64"],
        "mean_energy": mean_energy,
        "steps": steps,
    }


def probe_pretrain_qwen3_150m(
    device: Any,
    fineweb_bin: str,
    seed: int = 1337,
    sample_steps=(0, 500),
) -> Dict[str, Any]:
    """Measure exact gradient spectrum of Qwen3-150M on FineWeb-Edu at steps 0 and 500."""
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    from drift_tracker import select_probe_modules
    from subpolar.optim import forward_causal_lm_chunked_ce

    sample_set = set(sample_steps)
    max_step = max(sample_steps)

    arr = np.memmap(fineweb_bin, dtype=np.uint32, mode="r")
    seq_len = 1024
    micro_bs = 32
    grad_accum = 16
    max_start = len(arr) - seq_len - 1

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    mcfg = AutoConfig.from_pretrained(QWEN3_150M_CFG)
    model = AutoModelForCausalLM.from_config(mcfg).to(device=device, dtype=torch.bfloat16)
    model.train()
    probes = select_probe_modules(model)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    warmup = 100
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, float(s + 1) / float(warmup)))
    train_rng = torch.Generator(device="cpu").manual_seed(seed + 1000)

    def _run_accum_step(do_step: bool, compute_svd: bool, batch_rng: torch.Generator) -> Dict[str, Any]:
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            ix = torch.randint(0, max_start, (micro_bs,), generator=batch_rng).tolist()
            x_np = np.stack([arr[i : i + seq_len] for i in ix]).astype(np.int64)
            input_ids = torch.from_numpy(x_np).to(device)
            attn = torch.ones_like(input_ids)
            loss = forward_causal_lm_chunked_ce(model, input_ids, attn, input_ids, chunk_tokens=1024)
            (loss / grad_accum).backward()
            loss_acc += float(loss.detach().item()) / grad_accum
            del input_ids, attn, loss
        spec = analyze_probe_gradients(probes) if compute_svd else {}
        spec["loss"] = round(loss_acc, 6)
        if do_step:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        opt.zero_grad(set_to_none=True)
        return spec

    res: Dict[str, Any] = {
        "model": "qwen3_150m",
        "model_config": QWEN3_150M_CFG,
        "dataset": fineweb_bin,
        "total_bs": micro_bs * grad_accum,
        "seq_len": seq_len,
        "pretrain_steps": list(sample_steps),
    }
    for s in range(0, max_step + 1):
        if s in sample_set:
            probe_rng = torch.Generator(device="cpu").manual_seed(seed + 2000 + s * 101)
            batches = [_run_accum_step(do_step=False, compute_svd=True, batch_rng=probe_rng) for _ in range(3)]
            res[f"step_{s}"] = _aggregate_step_spectra(batches)
        if s < max_step:
            _run_accum_step(do_step=True, compute_svd=False, batch_rng=train_rng)

    del opt, sched, model, probes
    _cleanup_cuda()
    return res


def probe_sft_qwen3_4b_ot(
    device: Any,
    qwen3_4b_model: str,
    sft_data_dir: str,
    seed: int = 1337,
    n_steps: int = 4,
) -> Dict[str, Any]:
    """Measure exact gradient spectrum of Qwen3-4B-Base on OpenThoughts SFT (4 steps)."""
    import torch
    import transformers
    import data as SFT_DATA
    from drift_tracker import select_probe_modules
    from subpolar.optim import SubPolar, forward_causal_lm_chunked_ce, hidden_2d_modules

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok = transformers.AutoTokenizer.from_pretrained(qwen3_4b_model)
    SFT_DATA.ensure_chat_template_and_pad(tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        qwen3_4b_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.to(device)
    model.train()

    items = SFT_DATA.load_standardized_sft("openthoughts", n=512, max_tokens=2048, tok=tok, data_dir=sft_data_dir)
    micro_bs, grad_accum, max_len = 2, 16, 2048
    probes = select_probe_modules(model)
    hid_params = [m.weight for _, m in hidden_2d_modules(model, trainable_only=True)]
    hid_ids = {id(p) for p in hid_params}
    aux_params = [p for p in model.parameters() if p.requires_grad and id(p) not in hid_ids]
    opt = SubPolar(
        [{"params": hid_params, "use_subpolar": True, "lr": 5e-5}, {"params": aux_params, "use_subpolar": False, "lr": 5e-5}],
        rank=64,
        soft_spec_alpha=0.15,
        seed=seed,
        track_stats=False,
    )

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(items), generator=rng).tolist()
    step_spectra: List[Dict[str, Any]] = []
    pos = 0
    for s_idx in range(1, n_steps + 1):
        opt.zero_grad(set_to_none=True)
        closs = 0.0
        for _ in range(grad_accum):
            batch_items = [items[perm[(pos + i) % len(perm)]] for i in range(micro_bs)]
            pos += micro_bs
            input_ids, labels, attn = (x.to(device) for x in SFT_DATA.collate_sft(tok, batch_items, max_len=max_len))
            loss = forward_causal_lm_chunked_ce(model, input_ids, attn, labels, chunk_tokens=1024)
            (loss / grad_accum).backward()
            closs += float(loss.detach().item()) / grad_accum
            del input_ids, labels, attn, loss
        sp = analyze_probe_gradients(probes)
        sp["step"] = s_idx
        sp["loss"] = round(closs, 6)
        step_spectra.append(sp)
        opt.step()
        opt.zero_grad(set_to_none=True)

    res = {
        "model": qwen3_4b_model,
        "dataset": "openthoughts",
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "max_len": max_len,
        **_aggregate_step_spectra(step_spectra),
    }
    del opt, model, probes
    _cleanup_cuda()
    return res


def _load_dapo_items(dapo_jsonl: str) -> List[Dict[str, str]]:
    items: List[Dict[str, str]] = []
    with open(dapo_jsonl, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            prob = row.get("problem")
            ans = row.get("answer")
            if not prob or ans is None or str(ans).strip() == "":
                continue
            items.append({"id": str(row.get("id", len(items))), "problem": str(prob), "answer": str(ans)})
    return items


def _setup_grpo_tok(model_path: str):
    import transformers
    import data as SFT_DATA

    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    has_native_chat = bool(getattr(tok, "chat_template", None))
    SFT_DATA.ensure_chat_template_and_pad(tok)
    tok.padding_side = "left"
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for special_eos in ("<|im_end|>", "<|eot_id|>"):
        if special_eos in vocab:
            tid = int(vocab[special_eos])
            if tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
    return tok, has_native_chat, tuple(eos_ids)


def probe_grpo_qwen3_4b_dapo(
    device: Any,
    qwen3_4b_model: str,
    dapo_jsonl: str,
    seed: int = 1337,
    target_steps: int = 4,
) -> Dict[str, Any]:
    """Measure exact gradient spectrum of Qwen3-4B-Base on DAPO-Math-17k Dr.GRPO (4 steps)."""
    import torch
    import transformers
    import math_grader as MG
    import train_grpo as TG
    from drift_tracker import select_probe_modules
    from subpolar.optim import SubPolar, hidden_2d_modules

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok, has_native_chat, eos_tuple = _setup_grpo_tok(qwen3_4b_model)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        qwen3_4b_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    train_items = _load_dapo_items(dapo_jsonl)
    probes = select_probe_modules(model)
    hid_params = [m.weight for _, m in hidden_2d_modules(model, trainable_only=True)]
    hid_ids = {id(p) for p in hid_params}
    aux_params = [p for p in model.parameters() if p.requires_grad and id(p) not in hid_ids]
    opt = SubPolar(
        [{"params": hid_params, "use_subpolar": True, "lr": 3e-6}, {"params": aux_params, "use_subpolar": False, "lr": 1e-6}],
        rank=8,
        soft_spec_alpha=0.15,
        seed=seed,
        track_stats=False,
    )

    P, G, max_new_tokens, rollout_bs, train_micro_bs = 8, 8, 1024, 32, 2
    rng = random.Random(seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)

    step_spectra: List[Dict[str, Any]] = []
    attempts = 0
    while len(step_spectra) < target_steps and attempts < 16:
        attempts += 1
        if len(order) < P:
            order = list(range(len(train_items)))
            rng.shuffle(order)
        batch_items = [train_items[order.pop()] for _ in range(P)]
        prompt_strs = [TG.format_grpo_prompt(tok, it["problem"], has_native_chat) for it in batch_items]
        rep_prompts = [s for s in prompt_strs for _ in range(G)]
        rep_golds = [it["answer"] for it in batch_items for _ in range(G)]
        enc = tok(rep_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        prompt_ids = enc["input_ids"].to(device)
        prompt_attn = enc["attention_mask"].to(device)
        prompt_len = int(prompt_ids.shape[1])
        N_tot = int(prompt_ids.shape[0])

        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        gen_chunks: List[torch.Tensor] = []
        max_resp_seen = 0
        with torch.no_grad():
            for s0 in range(0, N_tot, rollout_bs):
                e0 = min(s0 + rollout_bs, N_tot)
                g_out = model.generate(
                    input_ids=prompt_ids[s0:e0],
                    attention_mask=prompt_attn[s0:e0],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(eos_tuple),
                    use_cache=True,
                )
                resp_only = g_out[:, prompt_len:]
                max_resp_seen = max(max_resp_seen, int(resp_only.shape[1]))
                gen_chunks.append(resp_only)

        T_resp = max(1, max_resp_seen)
        resp_ids = torch.full((N_tot, T_resp), tok.pad_token_id, device=device, dtype=prompt_ids.dtype)
        off = 0
        for ch in gen_chunks:
            b_sz, t_sz = ch.shape
            resp_ids[off : off + b_sz, :t_sz] = ch
            off += b_sz
        del gen_chunks
        torch.cuda.empty_cache()

        resp_mask = TG.build_response_mask(resp_ids, eos_tuple, pad_token_id=tok.pad_token_id)
        resp_texts = tok.batch_decode(resp_ids, skip_special_tokens=True)
        rewards_list = [MG.grade_response(txt, gold)[0] for txt, gold in zip(resp_texts, rep_golds)]
        rewards_2d = torch.tensor(rewards_list, device=device, dtype=torch.float32).view(P, G)
        adv_flat = TG.compute_group_advantages(rewards_2d, adv_norm="dr_grpo").reshape(-1)
        if float(adv_flat.abs().max().item()) <= 1e-12:
            del prompt_ids, prompt_attn, resp_ids, resp_mask
            torch.cuda.empty_cache()
            continue

        full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
        full_attn = torch.cat([prompt_attn, resp_mask.to(prompt_attn.dtype)], dim=1)
        model.config.use_cache = False
        old_logp = TG.compute_batch_logprobs(model, full_ids, full_attn, prompt_len, resp_ids, train_micro_bs)

        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        for s0 in range(0, N_tot, train_micro_bs):
            e0 = min(s0 + train_micro_bs, N_tot)
            mb_logits = model(input_ids=full_ids[s0:e0], attention_mask=full_attn[s0:e0]).logits
            mb_resp_logits = mb_logits[:, prompt_len - 1 : prompt_len - 1 + T_resp, :]
            mb_logp, _ = TG.gather_token_logprobs_and_entropy(mb_resp_logits, resp_ids[s0:e0])
            mb_loss, _ = TG.grpo_policy_loss(
                mb_logp,
                old_logp[s0:e0],
                resp_mask[s0:e0],
                adv_flat[s0:e0],
                clip_low=0.20,
                clip_high=0.28,
                loss_norm="dr_grpo",
                max_new_tokens=max_new_tokens,
                kl_coef=0.0,
            )
            loss_w = (e0 - s0) / float(N_tot)
            (mb_loss * loss_w).backward()
            ep_loss += float(mb_loss.detach().item()) * loss_w
            del mb_logits, mb_resp_logits, mb_logp, mb_loss

        sp = analyze_probe_gradients(probes)
        sp["attempt"] = attempts
        sp["reward_mean"] = round(float(rewards_2d.mean().item()), 4)
        sp["loss"] = round(ep_loss, 6)
        step_spectra.append(sp)
        opt.step()
        opt.zero_grad(set_to_none=True)
        del prompt_ids, prompt_attn, resp_ids, resp_mask, full_ids, full_attn, old_logp
        torch.cuda.empty_cache()

    res = {
        "model": qwen3_4b_model,
        "dataset": "dapo_math_17k",
        "P": P,
        "G": G,
        "max_new_tokens": max_new_tokens,
        "train_micro_bs": train_micro_bs,
        "rollout_attempts": attempts,
        **_aggregate_step_spectra(step_spectra),
    }
    del opt, model, probes
    _cleanup_cuda()
    return res


TABLE9_CELL_CODE = r'''
import json, os, sys, time
import torch
import transformers

cfg = json.loads(sys.argv[1])
repo_root = cfg["repo_root"]
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "examples", "sft"))
import train_sft as SFT
from subpolar.optim import LayerwiseStepController, hidden_2d_modules, summarize_state_bytes
from subpolar.optim.chunked_ce import forward_causal_lm_chunked_ce

torch.manual_seed(1337)
device = "cuda:0"
model_path = cfg["model_path"]
from_config = bool(cfg["from_config"])

try:
    if from_config:
        mcfg = transformers.AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        with torch.device(device):
            old_dtype = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            model = transformers.AutoModelForCausalLM.from_config(mcfg, attn_implementation="sdpa")
            torch.set_default_dtype(old_dtype)
    else:
        model = transformers.AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, attn_implementation="sdpa", device_map={"": device}
        )

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

    class DummyArgs:
        pass

    a = DummyArgs()
    a.optimizer = cfg["optimizer"]
    a.lr = float(cfg.get("lr", 5e-5))
    a.aux_adamw_lr = float(cfg.get("aux_lr", a.lr))
    a.vocab_lr = float(cfg.get("vocab_lr", 1e-5))
    a.weight_decay = 0.0
    a.beta1 = 0.9
    a.muon_momentum = 0.95
    a.rank = int(cfg.get("rank", 64))
    a.vocab_rank = int(cfg.get("vocab_rank", 64))
    a.rank_rule = "fixed"
    a.soft_spec_alpha = 0.15
    a.vocab_soft_spec_alpha = 0.15
    a.embed_opt = cfg.get("embed_opt", "adafactor_nolr")
    a.sft_rms_match = 0
    a.update_proj_gap = 200
    a.opt_scale = 1.0
    a.seed = 1337

    hidden = hidden_2d_modules(model, trainable_only=True)
    opt = SFT.build_optimizer(a, model, hidden)
    lw_ctrl = LayerwiseStepController(opt, max_grad_norm=1.0, offload_grad_accum=False)

    B = int(cfg.get("micro_bs", 1))
    L = int(cfg["seq_len"])
    V = int(model.config.vocab_size)
    warmup_steps = int(cfg.get("warmup_steps", 1))
    measure_steps = int(cfg.get("measure_steps", 2))

    input_ids = torch.randint(0, V, (B, L), device=device, dtype=torch.long)
    attn = torch.ones_like(input_ids)
    labels = input_ids.clone()

    def run_one_step():
        opt.zero_grad(set_to_none=True)
        lw_ctrl.reset_accum()
        loss = forward_causal_lm_chunked_ce(model, input_ids, attn, labels, chunk_tokens=1024)
        with lw_ctrl.step_on_backward(True):
            loss.backward()
        lw_ctrl.pop_grad_norm()
        opt.step()

    for _ in range(warmup_steps):
        run_one_step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    for _ in range(measure_steps):
        run_one_step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0

    sb = summarize_state_bytes(opt, model)
    peak_alloc_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_res_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
    peak_alloc_gb = torch.cuda.max_memory_allocated() / 1e9
    lw_ctrl.remove()

    out = dict(
        status="OK",
        oom=False,
        weight_gib=round(weight_bytes / (1024 ** 3), 3),
        state_2d_mib=round(sb["state_2d_bytes"] / (1024 ** 2), 2),
        vocab_state_mib=round(sb["vocab_state_bytes"] / (1024 ** 2), 2),
        total_state_gib=round(sb["total_state_bytes"] / (1024 ** 3), 4),
        peak_alloc_gib=round(peak_alloc_gib, 3),
        peak_alloc_gb=round(peak_alloc_gb, 3),
        peak_reserved_gib=round(peak_res_gib, 3),
        step_s=round(dt / measure_steps, 4),
        tok_s=round((B * L * measure_steps) / max(dt, 1e-6), 1),
        fits_24gb=(peak_alloc_gb <= 24.0),
        fits_48gb=(peak_alloc_gb <= 48.0),
        fits_80gb=(peak_alloc_gb <= 80.0),
        fits_24gib_res=(peak_res_gib <= 24.0),
        fits_48gib_res=(peak_res_gib <= 48.0),
        fits_80gib_res=(peak_res_gib <= 80.0),
    )
    print("RESULT_JSON:" + json.dumps(out), flush=True)
except torch.cuda.OutOfMemoryError as exc:
    print("RESULT_JSON:" + json.dumps({"status": "OOM", "oom": True, "error": str(exc)[:300]}), flush=True)
'''


def probe_table9_counterfactual(
    gpu: int,
    qwen3_8b_model: str,
    qwen3_14b_model: str,
    offline: bool = False,
) -> Dict[str, Any]:
    """Run isolated 3-factor VRAM counterfactual probes (embed_opt=adafactor_nolr + lw=1)."""
    env = os.environ.copy()
    if not env.get("CUDA_VISIBLE_DEVICES", "").strip():
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    models = [
        ("Qwen3-8B-Base", qwen3_8b_model, False),
        ("Qwen3-14B-Base", qwen3_14b_model, True),
    ]
    methods = [
        ("adamw8bit", dict(optimizer="adamw8bit", rank=64)),
        ("muon8bit", dict(optimizer="muon8bit", rank=64)),
        ("apollo_r64", dict(optimizer="apollo", rank=64)),
    ]

    cells: List[Dict[str, Any]] = []
    for mname, mpath, fcfg in models:
        for opt_label, okw in methods:
            cell = dict(
                repo_root=str(REPO_ROOT),
                model_name=mname,
                model_path=mpath,
                from_config=fcfg,
                seq_len=2048,
                micro_bs=1,
                ga=1,
                chunked_ce=1,
                gradient_checkpointing=1,
                embed_opt="adafactor_nolr",
                lw=1,
                method=f"{opt_label}+adafvoc+lw1",
                warmup_steps=1,
                measure_steps=2,
                **okw,
            )
            t0 = time.time()
            proc = subprocess.run(
                [sys.executable, "-c", TABLE9_CELL_CODE, json.dumps(cell)],
                env=env,
                capture_output=True,
                text=True,
                timeout=420,
            )
            res: Optional[Dict[str, Any]] = None
            for ln in proc.stdout.splitlines():
                if ln.startswith("RESULT_JSON:"):
                    res = json.loads(ln[len("RESULT_JSON:") :])
                    break
            if res is None:
                err = (proc.stderr or proc.stdout or "")[-400:]
                if "OutOfMemoryError" in err or "CUDA out of memory" in err:
                    res = {"status": "OOM", "oom": True, "error": "CUDA OutOfMemoryError"}
                else:
                    res = {"status": "ERROR", "oom": False, "error": err}
            res["wall_cell_s"] = round(time.time() - t0, 1)
            rec = {
                "model_name": mname,
                "seq_len": 2048,
                "micro_bs": 1,
                "chunked_ce": 1,
                "gradient_checkpointing": 1,
                "embed_opt": "adafactor_nolr",
                "layerwise_step": 1,
                "optimizer_label": opt_label,
                **res,
            }
            cells.append(rec)
            print(
                f"[mechanistic_probes] counterfactual {mname:14s} | {opt_label:10s} -> {rec['status']} "
                f"oom={rec.get('oom')} peak={rec.get('peak_alloc_gb', 'N/A')}GB",
                flush=True,
            )
    return {"cells": cells}


def probe_real_lora_merge_drift(
    device: Any,
    qwen3_4b_model: str,
    dapo_jsonl: str,
    lora_r: int,
    lr: float = 1e-5,
    n_steps: int = 15,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Run 15-step real DAPO-Math-17k GRPO update with All-Linear LoRA, then measure merge KL & IS-ratio drift."""
    import torch
    import torch.nn.functional as F
    import transformers

    sys.modules.setdefault("transformer_engine", None)
    from peft import LoraConfig, get_peft_model
    import math_grader as MG
    import train_grpo as TG
    import train_sft as SFT
    from subpolar.optim import hidden_2d_modules

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok, has_native_chat, eos_tuple = _setup_grpo_tok(qwen3_4b_model)
    base = transformers.AutoModelForCausalLM.from_pretrained(
        qwen3_4b_model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    lcfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_r * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lcfg)
    lora_dtypes = sorted({str(p.dtype) for n, p in model.named_parameters() if "lora_" in n})

    class OptArgs:
        optimizer = "adamw"
        aux_adamw_lr = lr
        vocab_lr = lr
        vocab_rank = 64
        vocab_soft_spec_alpha = 0.15
        embed_opt = "adamw"
        weight_decay = 0.0
        beta1 = 0.9
        muon_momentum = 0.95
        rank = 64
        rank_rule = "fixed"
        soft_spec_alpha = 0.0
        sft_rms_match = 0
        update_proj_gap = 200
        opt_scale = 1.0

    OptArgs.lr = lr
    OptArgs.seed = seed
    hidden = hidden_2d_modules(model, trainable_only=True)
    opt = SFT.build_optimizer(OptArgs, model, hidden)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: SFT.lr_lambda_cosine(s, 300, 30, 0.1))

    train_items = _load_dapo_items(dapo_jsonl)
    rng = random.Random(seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)

    P, G, max_new_tokens, rollout_bs, train_micro_bs = 8, 8, 1024, 32, 2
    opt_steps = 0
    skips = 0
    rewards_hist: List[float] = []
    eval_bundle: Optional[Dict[str, Any]] = None

    for step in range(1, n_steps + 1):
        if len(order) < P:
            order = list(range(len(train_items)))
            rng.shuffle(order)
        batch_items = [train_items[order.pop()] for _ in range(P)]
        prompt_strs = [TG.format_grpo_prompt(tok, it["problem"], has_native_chat) for it in batch_items]
        rep_prompts = [s for s in prompt_strs for _ in range(G)]
        rep_golds = [it["answer"] for it in batch_items for _ in range(G)]
        enc = tok(rep_prompts, return_tensors="pt", padding=True, truncation=True, max_length=512)
        prompt_ids = enc["input_ids"].to(device)
        prompt_attn = enc["attention_mask"].to(device)
        prompt_len = int(prompt_ids.shape[1])
        N_tot = int(prompt_ids.shape[0])

        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        gen_chunks: List[torch.Tensor] = []
        max_resp_seen = 0
        with torch.no_grad():
            for s0 in range(0, N_tot, rollout_bs):
                e0 = min(s0 + rollout_bs, N_tot)
                g_out = model.generate(
                    input_ids=prompt_ids[s0:e0],
                    attention_mask=prompt_attn[s0:e0],
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(eos_tuple),
                    use_cache=True,
                )
                resp_only = g_out[:, prompt_len:]
                max_resp_seen = max(max_resp_seen, int(resp_only.shape[1]))
                gen_chunks.append(resp_only)

        T_resp = max(1, max_resp_seen)
        resp_ids = torch.full((N_tot, T_resp), tok.pad_token_id, device=device, dtype=prompt_ids.dtype)
        off = 0
        for ch in gen_chunks:
            b_sz, t_sz = ch.shape
            resp_ids[off : off + b_sz, :t_sz] = ch
            off += b_sz
        del gen_chunks
        torch.cuda.empty_cache()

        resp_mask = TG.build_response_mask(resp_ids, eos_tuple, pad_token_id=tok.pad_token_id)
        resp_texts = tok.batch_decode(resp_ids, skip_special_tokens=True)
        rewards_list = [MG.grade_response(txt, gold)[0] for txt, gold in zip(resp_texts, rep_golds)]
        rewards_2d = torch.tensor(rewards_list, device=device, dtype=torch.float32).view(P, G)
        rewards_hist.append(float(rewards_2d.mean().item()))
        adv_flat = TG.compute_group_advantages(rewards_2d, adv_norm="dr_grpo").reshape(-1)

        full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
        full_attn = torch.cat([prompt_attn, resp_mask.to(prompt_attn.dtype)], dim=1)

        if float(adv_flat.abs().max().item()) > 1e-12:
            model.config.use_cache = False
            old_logp = TG.compute_batch_logprobs(model, full_ids, full_attn, prompt_len, resp_ids, train_micro_bs)
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.train()
            opt.zero_grad(set_to_none=True)
            for s0 in range(0, N_tot, train_micro_bs):
                e0 = min(s0 + train_micro_bs, N_tot)
                mb_logits = model(input_ids=full_ids[s0:e0], attention_mask=full_attn[s0:e0]).logits
                mb_resp_logits = mb_logits[:, prompt_len - 1 : prompt_len - 1 + T_resp, :]
                mb_logp, _ = TG.gather_token_logprobs_and_entropy(mb_resp_logits, resp_ids[s0:e0])
                mb_loss, _ = TG.grpo_policy_loss(
                    mb_logp,
                    old_logp[s0:e0],
                    resp_mask[s0:e0],
                    adv_flat[s0:e0],
                    clip_low=0.20,
                    clip_high=0.28,
                    loss_norm="dr_grpo",
                    max_new_tokens=max_new_tokens,
                    kl_coef=0.0,
                )
                ((e0 - s0) / float(N_tot) * mb_loss).backward()
                del mb_logits, mb_resp_logits, mb_logp, mb_loss
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            opt_steps += 1
            del old_logp
        else:
            skips += 1

        if step == n_steps:
            eval_bundle = {
                "full_ids": full_ids.detach().cpu(),
                "full_attn": full_attn.detach().cpu(),
                "resp_ids": resp_ids.detach().cpu(),
                "resp_mask": resp_mask.detach().cpu(),
                "prompt_len": prompt_len,
                "T_resp": T_resp,
            }

        del prompt_ids, prompt_attn, resp_ids, resp_mask, full_ids, full_attn
        torch.cuda.empty_cache()

    assert eval_bundle is not None
    full_ids_c = eval_bundle["full_ids"]
    full_attn_c = eval_bundle["full_attn"]
    resp_ids_c = eval_bundle["resp_ids"]
    resp_mask_c = eval_bundle["resp_mask"]
    prompt_len = eval_bundle["prompt_len"]
    T_resp = eval_bundle["T_resp"]
    N_eval = int(full_ids_c.shape[0])

    kl_seqs = min(8, N_eval)
    unmerged_tgt_logps: List[torch.Tensor] = []
    unmerged_full_cpu: List[torch.Tensor] = []

    model.eval()
    model.gradient_checkpointing_disable()
    model.config.use_cache = False
    with torch.no_grad():
        for i in range(N_eval):
            ids_i = full_ids_c[i : i + 1].to(device)
            attn_i = full_attn_c[i : i + 1].to(device)
            r_i = resp_ids_c[i : i + 1].to(device)
            logits_u = model(input_ids=ids_i, attention_mask=attn_i).logits[:, prompt_len - 1 : prompt_len - 1 + T_resp, :]
            lp_tgt, _ = TG.gather_token_logprobs_and_entropy(logits_u, r_i, chunk_size=128)
            unmerged_tgt_logps.append(lp_tgt.squeeze(0).cpu())
            if i < kl_seqs:
                valid_len = int(resp_mask_c[i].sum().item())
                if valid_len > 0:
                    chunks = []
                    for s0 in range(0, valid_len, 128):
                        e0 = min(s0 + 128, valid_len)
                        lsm = F.log_softmax(logits_u[0, s0:e0, :].float(), dim=-1).cpu()
                        chunks.append(lsm)
                    unmerged_full_cpu.append(torch.cat(chunks, dim=0))
                else:
                    unmerged_full_cpu.append(torch.empty((0, logits_u.size(-1)), dtype=torch.float32))
            del ids_i, attn_i, r_i, logits_u
            torch.cuda.empty_cache()

    del opt, sched
    _cleanup_cuda()
    merged_model = model.merge_and_unload()
    merged_model.eval()
    merged_model.config.use_cache = False

    merged_tgt_logps: List[torch.Tensor] = []
    kl_vals_all: List[torch.Tensor] = []

    with torch.no_grad():
        for i in range(N_eval):
            ids_i = full_ids_c[i : i + 1].to(device)
            attn_i = full_attn_c[i : i + 1].to(device)
            r_i = resp_ids_c[i : i + 1].to(device)
            logits_m = merged_model(input_ids=ids_i, attention_mask=attn_i).logits[:, prompt_len - 1 : prompt_len - 1 + T_resp, :]
            lp_tgt_m, _ = TG.gather_token_logprobs_and_entropy(logits_m, r_i, chunk_size=128)
            merged_tgt_logps.append(lp_tgt_m.squeeze(0).cpu())
            if i < kl_seqs and unmerged_full_cpu[i].numel() > 0:
                valid_len = unmerged_full_cpu[i].shape[0]
                for s0 in range(0, valid_len, 128):
                    e0 = min(s0 + 128, valid_len)
                    lsm_m = F.log_softmax(logits_m[0, s0:e0, :].float(), dim=-1)
                    lsm_u = unmerged_full_cpu[i][s0:e0].to(device)
                    kl_tok = (lsm_u.exp() * (lsm_u - lsm_m)).sum(dim=-1).clamp_min(0.0).cpu()
                    kl_vals_all.append(kl_tok)
                    del lsm_m, lsm_u
            del ids_i, attn_i, r_i, logits_m
            torch.cuda.empty_cache()

    logp_u_all = torch.stack(unmerged_tgt_logps, dim=0)
    logp_m_all = torch.stack(merged_tgt_logps, dim=0)
    mask_bool = resp_mask_c > 0.5
    u_tok = logp_u_all[mask_bool]
    m_tok = logp_m_all[mask_bool]

    abs_dlogp = (m_tok - u_tok).abs()
    is_drift_m_over_u = (torch.exp(m_tok - u_tok) - 1.0).abs()
    is_drift_u_over_m = (torch.exp(u_tok - m_tok) - 1.0).abs()
    kl_cat = torch.cat(kl_vals_all, dim=0) if kl_vals_all else torch.zeros(1)

    res = {
        "model": qwen3_4b_model,
        "lora_r": lora_r,
        "lora_alpha": lora_r * 2,
        "lr": lr,
        "lora_dtypes": lora_dtypes,
        "grpo_steps": n_steps,
        "optimizer_steps_taken": opt_steps,
        "skipped_zero_steps": skips,
        "mean_rollout_reward": round(sum(rewards_hist) / max(1, len(rewards_hist)), 4),
        "n_eval_sequences": N_eval,
        "n_eval_valid_tokens": int(mask_bool.sum().item()),
        "n_kl_sequences": kl_seqs,
        "n_kl_valid_tokens": int(kl_cat.numel()),
        "mean_is_ratio_drift": float(is_drift_m_over_u.mean().item()),
        "max_is_ratio_drift": float(is_drift_m_over_u.max().item()),
        "p99_is_ratio_drift": float(torch.quantile(is_drift_m_over_u, 0.99).item()),
        "max_is_ratio_drift_pct": round(float(is_drift_m_over_u.max().item()) * 100.0, 4),
        "mean_is_ratio_drift_u_over_m": float(is_drift_u_over_m.mean().item()),
        "max_is_ratio_drift_u_over_m": float(is_drift_u_over_m.max().item()),
        "mean_abs_delta_logp": float(abs_dlogp.mean().item()),
        "p99_abs_delta_logp": float(torch.quantile(abs_dlogp, 0.99).item()),
        "max_abs_delta_logp": float(abs_dlogp.max().item()),
        "mean_forward_kl_nats": float(kl_cat.mean().item()),
        "max_forward_kl_nats": float(kl_cat.max().item()),
    }
    del merged_model, unmerged_full_cpu
    _cleanup_cuda()
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Mechanistic gradient-spectrum, VRAM counterfactual, and real LoRA merge-drift probes.")
    ap.add_argument("--gpu", type=int, default=0, help="CUDA GPU index.")
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument(
        "--probes",
        default="all",
        help="Comma-separated list of probes to run: all, or subset of {spectrum,counterfactual,lora_drift}.",
    )
    ap.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / HF_DATASETS_OFFLINE.")
    ap.add_argument("--model_root", default=os.environ.get("SUBPOLAR_MODEL_ROOT"), help="Optional local directory containing model folders.")
    ap.add_argument("--qwen3_4b_model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--qwen3_8b_model", default="Qwen/Qwen3-8B-Base")
    ap.add_argument("--qwen3_14b_model", default="Qwen/Qwen3-14B-Base")
    ap.add_argument(
        "--fineweb_bin",
        default=os.environ.get("SUBPOLAR_FINEWEB_BIN", "data/fineweb-edu-qwen3-u32/train_4b.bin"),
    )
    ap.add_argument(
        "--dapo_jsonl",
        default=os.environ.get("SUBPOLAR_DAPO_JSONL", "data/datasets/DAPO-Math-17k/unique_17k.jsonl"),
    )
    ap.add_argument(
        "--sft_data_dir",
        default=os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"),
    )
    args = ap.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_DATASETS_OFFLINE"] = "1"

    valid = {"spectrum", "counterfactual", "lora_drift"}
    if args.probes.strip().lower() == "all":
        selected = set(valid)
    else:
        selected = {x.strip().lower() for x in args.probes.split(",") if x.strip()}
        unknown = selected - valid
        if unknown:
            raise ValueError(f"Unknown probes: {sorted(unknown)}; valid choices are {sorted(valid)} or 'all'.")

    qwen3_4b = _resolve_model(args.qwen3_4b_model, "Qwen3-4B-Base", args.model_root)
    qwen3_8b = _resolve_model(args.qwen3_8b_model, "Qwen3-8B-Base", args.model_root)
    qwen3_14b = _resolve_model(args.qwen3_14b_model, "Qwen3-14B-Base", args.model_root, from_config=True)

    import torch

    t0 = time.time()
    host = socket.gethostname()
    device = _resolve_cuda_device(args.gpu)
    pre_snap = _query_gpu_snapshot(args.gpu)

    out_data: Dict[str, Any] = {
        "meta": {
            "hostname": host,
            "gpu_index": args.gpu,
            "gpu_name": torch.cuda.get_device_name(device),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seed": args.seed,
            "selected_probes": sorted(selected),
            "pre_nvidia_smi": pre_snap,
        },
        "a_community_grad_spectrum": {},
        "b_table9_counterfactual_vram": {},
        "c_real_lora_merge_drift": {},
    }

    if "spectrum" in selected:
        print("[mechanistic_probes] (a1) Qwen3-150M FineWeb-Edu spectrum (steps 0, 500)...", flush=True)
        out_data["a_community_grad_spectrum"]["qwen3_150m_pretrain"] = probe_pretrain_qwen3_150m(
            device, args.fineweb_bin, seed=args.seed
        )
        print("[mechanistic_probes] (a2) Qwen3-4B-Base OpenThoughts SFT spectrum (4 steps)...", flush=True)
        out_data["a_community_grad_spectrum"]["qwen3_4b_openthoughts_sft"] = probe_sft_qwen3_4b_ot(
            device, qwen3_4b, args.sft_data_dir, seed=args.seed
        )
        print("[mechanistic_probes] (a3) Qwen3-4B-Base DAPO-Math-17k RLVR spectrum (4 steps)...", flush=True)
        out_data["a_community_grad_spectrum"]["qwen3_4b_dapo_grpo"] = probe_grpo_qwen3_4b_dapo(
            device, qwen3_4b, args.dapo_jsonl, seed=args.seed
        )

    if "counterfactual" in selected:
        print("[mechanistic_probes] (b) 3-factor VRAM counterfactual probe...", flush=True)
        out_data["b_table9_counterfactual_vram"] = probe_table9_counterfactual(
            args.gpu, qwen3_8b, qwen3_14b, offline=args.offline
        )

    if "lora_drift" in selected:
        print("[mechanistic_probes] (c1) Real 15-step DAPO GRPO LoRA r=16 (lr=1e-5) merge drift...", flush=True)
        out_data["c_real_lora_merge_drift"]["lora_r16_lr1e5"] = probe_real_lora_merge_drift(
            device, qwen3_4b, args.dapo_jsonl, lora_r=16, lr=1e-5, n_steps=15, seed=args.seed
        )
        print("[mechanistic_probes] (c2) Real 15-step DAPO GRPO LoRA r=64 (lr=1e-5) merge drift...", flush=True)
        out_data["c_real_lora_merge_drift"]["lora_r64_lr1e5"] = probe_real_lora_merge_drift(
            device, qwen3_4b, args.dapo_jsonl, lora_r=64, lr=1e-5, n_steps=15, seed=args.seed
        )

    out_data["meta"]["elapsed_s"] = round(time.time() - t0, 1)
    out_data["meta"]["post_nvidia_smi"] = _query_gpu_snapshot(args.gpu)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"[mechanistic_probes] COMPLETE in {out_data['meta']['elapsed_s']}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
