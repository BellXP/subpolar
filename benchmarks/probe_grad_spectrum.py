#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""3-Regime Exact FP32 Gradient Singular-Value Spectrum Probe.

Measures exact FP32 gradient singular spectra (sigma_i / sigma_1, cumulative energy E(k) for
k in {1,2,4,8,16,32,64,128,256}, Roy-Vetterli erank / d_min, stable rank srank / d_min) across
the 9 canonical hidden matrices ({0, L//2, L-1} x {self_attn.q_proj, self_attn.o_proj, mlp.down_proj})
for:
  1. 56-matrix compact Transformer (d=512, FFN=1280) FineWeb-Edu pretraining (configurable --pretrain_steps, default 0,50,500,1000, 3 batches each);
  2. Qwen3-4B-Base Nemotron Math SFT (3 accumulated steps, micro_bs=2, grad_accum=16);
  3. Qwen3-4B-Base Hendrycks MATH L4-L5 Dr.GRPO (3 non-degenerate on-policy steps).

Note: Full multi-scale paper spectra are produced by benchmarks/probes/run_spectrum_drift_probes.py and benchmarks/probes/probe_ckpt_spectrum.py.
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
from typing import Any, Dict, List, Optional

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
PRETRAIN_DIR = os.path.join(REPO_ROOT, "examples", "pretrain")
SFT_DIR = os.path.join(REPO_ROOT, "examples", "sft")
RL_DIR = os.path.join(REPO_ROOT, "examples", "rl")
for _p in (REPO_ROOT, PRETRAIN_DIR, SFT_DIR, RL_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from drift_tracker import compute_sv_metrics, select_probe_modules  # noqa: E402

ENERGY_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def _query_gpu_snapshot(gpu_idx: int) -> Dict[str, Any]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu_idx),
        ],
        text=True,
    ).strip()
    parts = [p.strip() for p in out.split(",")]
    return {
        "index": int(parts[0]),
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_total_mib": int(parts[3]),
        "utilization_gpu_pct": int(parts[4]),
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def _resolve_cuda_device(gpu_idx: int) -> torch.device:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        return torch.device("cuda:0")
    torch.cuda.set_device(gpu_idx)
    return torch.device(f"cuda:{gpu_idx}")


@torch.no_grad()
def analyze_probe_gradients(probes: Dict[str, torch.nn.Module]) -> Dict[str, Any]:
    """Compute exact FP32 SVD spectrum summary over the 9 canonical probe gradients."""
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
    return {
        "num_steps": n,
        "mean_erank": round(sum(s["mean_erank"] for s in steps) / n, 4),
        "mean_erank_over_dmin": round(sum(s["mean_erank_over_dmin"] for s in steps) / n, 6),
        "mean_srank": round(sum(s["mean_srank"] for s in steps) / n, 4),
        "mean_srank_over_dmin": round(sum(s["mean_srank_over_dmin"] for s in steps) / n, 6),
        "mean_energy": {
            f"E_{k}": round(sum(s["mean_energy"][f"E_{k}"] for s in steps) / n, 6)
            for k in ENERGY_KS
        },
        "steps": steps,
    }


def probe_pretrain_llama60m(
    device: torch.device,
    seed: int = 1337,
    pretrain_steps: str = "0,50,500,1000",
    pretrain_warmup: int = 100,
    bin_path: Optional[str] = None,
    cfg_path: Optional[str] = None,
) -> Dict[str, Any]:
    from transformers import AutoConfig
    from peft_pretraining.modeling_llama import LlamaForCausalLM

    sample_steps = sorted({int(x.strip()) for x in str(pretrain_steps).split(",") if x.strip()})
    if not sample_steps or any(s < 0 for s in sample_steps):
        raise ValueError(f"Invalid --pretrain_steps: {pretrain_steps!r}")
    sample_set = set(sample_steps)
    max_step = max(sample_steps)

    cfg_path = cfg_path or os.path.join(PRETRAIN_DIR, "configs", "llama_60m.json")
    bin_path = bin_path or os.environ.get(
        "SUBPOLAR_FINEWEB_BIN",
        os.path.join(os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"), "fineweb_edu_qwen3", "train.bin"),
    )
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    train_arr = arr[:-20_000_000]
    seq_len = 256
    micro_bs = 64
    grad_accum = 8  # total_bs = 512
    max_start = len(train_arr) - seq_len - 1

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model_cfg = AutoConfig.from_pretrained(cfg_path)
    model = LlamaForCausalLM(model_cfg).to(device=device, dtype=torch.bfloat16)
    model.train()
    probes = select_probe_modules(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    # Apply linear warmup matching Track 1 lr_lambda when max_step >= pretrain_warmup (0 disables).
    eff_warmup = int(pretrain_warmup) if (int(pretrain_warmup) > 0 and max_step >= int(pretrain_warmup)) else 0
    sched = (
        torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, float(s + 1) / float(eff_warmup))
        )
        if eff_warmup > 0
        else None
    )
    train_rng = torch.Generator(device="cpu").manual_seed(seed + 1000)

    def _run_accum_step(do_step: bool, compute_svd: bool = True, batch_rng: Optional[torch.Generator] = None) -> Dict[str, Any]:
        use_rng = train_rng if batch_rng is None else batch_rng
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            ix = torch.randint(0, max_start, (micro_bs,), generator=use_rng).tolist()
            x_np = np.stack([train_arr[i : i + seq_len] for i in ix]).astype(np.int64)
            input_ids = torch.from_numpy(x_np).to(device)
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=input_ids)
            (out.loss / grad_accum).backward()
            loss_acc += float(out.loss.detach().item()) / grad_accum
        spec = analyze_probe_gradients(probes) if compute_svd else {}
        spec["loss"] = round(loss_acc, 6)
        if do_step:
            opt.step()
            if sched is not None:
                sched.step()
        opt.zero_grad(set_to_none=True)
        return spec

    res: Dict[str, Any] = {
        "model": "llama_60m",
        "dataset": bin_path,
        "total_bs": micro_bs * grad_accum,
        "seq_len": seq_len,
        "pretrain_steps": sample_steps,
        "pretrain_warmup": eff_warmup,
    }
    for s in range(0, max_step + 1):
        if s in sample_set:
            probe_rng_s = torch.Generator(device="cpu").manual_seed(seed + 2000 + s * 101)
            batches = [_run_accum_step(do_step=False, compute_svd=True, batch_rng=probe_rng_s) for _ in range(3)]
            res[f"step_{s}"] = _aggregate_step_spectra(batches)
        if s < max_step:
            _run_accum_step(do_step=True, compute_svd=False, batch_rng=train_rng)
    del opt, model, probes
    gc.collect()
    torch.cuda.empty_cache()
    return res


def probe_sft_qwen3_4b(device: torch.device, seed: int = 1337, model_path: str = "Qwen/Qwen3-4B-Base") -> Dict[str, Any]:
    import transformers
    import data as D
    from subpolar.optim import SubPolar

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.to(device)
    model.train()

    items = D.load_nemotron_math(n=512, max_tokens=1024, tok=tok)
    micro_bs, grad_accum, max_len = 2, 16, 1024
    probes = select_probe_modules(model)
    hid_params = [m.weight for _, m in __import__("train_sft").hidden_2d_modules(model)]
    hid_ids = {id(p) for p in hid_params}
    aux_params = [p for p in model.parameters() if p.requires_grad and id(p) not in hid_ids]
    opt = SubPolar(
        [{"params": hid_params, "use_subpolar": True, "lr": 5e-5}, {"params": aux_params, "use_subpolar": False, "lr": 1e-4}],
        rank=64,
        soft_spec_alpha=0.15,
        seed=seed,
        track_stats=False,
    )

    rng = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(items), generator=rng).tolist()
    step_spectra: List[Dict[str, Any]] = []
    pos = 0
    for s_idx in range(1, 4):
        opt.zero_grad(set_to_none=True)
        closs = 0.0
        for _ in range(grad_accum):
            batch_items = [items[perm[(pos + i) % len(perm)]] for i in range(micro_bs)]
            pos += micro_bs
            input_ids, labels, attn = (x.to(device) for x in D.collate_sft(tok, batch_items, max_len=max_len))
            out = model(input_ids=input_ids, attention_mask=attn, labels=labels)
            (out.loss / grad_accum).backward()
            closs += float(out.loss.detach().item()) / grad_accum
        sp = analyze_probe_gradients(probes)
        sp["step"] = s_idx
        sp["loss"] = round(closs, 6)
        step_spectra.append(sp)
        opt.step()
        opt.zero_grad(set_to_none=True)

    res = {
        "model": model_path,
        "dataset": "nemotron_math",
        "micro_bs": micro_bs,
        "grad_accum": grad_accum,
        "max_len": max_len,
        **_aggregate_step_spectra(step_spectra),
    }
    del opt, model, probes
    gc.collect()
    torch.cuda.empty_cache()
    return res


def probe_grpo_qwen3_4b(device: torch.device, seed: int = 1337, model_path: str = "Qwen/Qwen3-4B-Base") -> Dict[str, Any]:
    import transformers
    import math_grader as MG
    import train_grpo as TG
    import train_sft as SFT
    from subpolar.optim import SubPolar

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tok = transformers.AutoTokenizer.from_pretrained(model_path)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = [tok.eos_token_id]
    im_end_id = tok.convert_tokens_to_ids("<|im_end|>")
    if isinstance(im_end_id, int) and im_end_id >= 0 and im_end_id not in eos_ids:
        eos_ids.append(im_end_id)
    eos_tuple = tuple(eos_ids)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    train_items = MG.load_hendrycks_math(split="train", min_level=4, max_level=5, data_dir=MG.DEFAULT_MATH_DIR)
    probes = select_probe_modules(model)
    hidden = SFT.hidden_2d_modules(model)
    hid_params = [m.weight for _, m in hidden]
    hid_ids = {id(p) for p in hid_params}
    aux_params = [p for p in model.parameters() if p.requires_grad and id(p) not in hid_ids]
    opt = SubPolar(
        [{"params": hid_params, "use_subpolar": True, "lr": 3e-5}, {"params": aux_params, "use_subpolar": False, "lr": 1e-5}],
        rank=64,
        soft_spec_alpha=0.15,
        seed=seed,
        track_stats=False,
    )

    P, G, max_new_tokens, train_micro_bs = 8, 8, 1280, 4
    rng = random.Random(seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)

    step_spectra: List[Dict[str, Any]] = []
    attempts = 0
    while len(step_spectra) < 3 and attempts < 12:
        attempts += 1
        if len(order) < P:
            order = list(range(len(train_items)))
            rng.shuffle(order)
        batch_items = [train_items[order.pop()] for _ in range(P)]
        prompt_strs = [
            tok.apply_chat_template(
                [{"role": "system", "content": MG.SYSTEM_PROMPT}, {"role": "user", "content": it["problem"]}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for it in batch_items
        ]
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
        with torch.no_grad():
            g_out = model.generate(
                input_ids=prompt_ids,
                attention_mask=prompt_attn,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=1.0,
                top_p=0.95,
                pad_token_id=tok.pad_token_id,
                eos_token_id=list(eos_tuple),
                use_cache=True,
            )
        resp_ids = g_out[:, prompt_len:]
        if resp_ids.shape[1] == 0:
            resp_ids = torch.full((N_tot, 1), tok.pad_token_id, device=device, dtype=prompt_ids.dtype)
        resp_mask = TG.build_response_mask(resp_ids, eos_tuple, pad_token_id=tok.pad_token_id)
        resp_texts = tok.batch_decode(resp_ids, skip_special_tokens=True)
        rewards_list = [MG.grade_response(txt, gold)[0] for txt, gold in zip(resp_texts, rep_golds)]
        rewards_2d = torch.tensor(rewards_list, device=device, dtype=torch.float32).view(P, G)
        adv_flat = TG.compute_group_advantages(rewards_2d, adv_norm="dr_grpo").reshape(-1)
        if float(adv_flat.abs().max().item()) <= 1e-12:
            del prompt_ids, prompt_attn, resp_ids, resp_mask, g_out
            torch.cuda.empty_cache()
            continue

        full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
        full_attn = torch.cat([prompt_attn, resp_mask.to(prompt_attn.dtype)], dim=1)
        T_resp = int(resp_ids.shape[1])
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
        del prompt_ids, prompt_attn, resp_ids, resp_mask, full_ids, full_attn, old_logp, g_out
        torch.cuda.empty_cache()

    res = {
        "model": model_path,
        "dataset": "hendrycks_math_L4_L5",
        "P": P,
        "G": G,
        "max_new_tokens": max_new_tokens,
        "train_micro_bs": train_micro_bs,
        "rollout_attempts": attempts,
        **_aggregate_step_spectra(step_spectra),
    }
    del opt, model, probes
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True, help="Physical GPU index (must match CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--regimes", default="pretrain,sft,grpo", help="Comma-separated subset of pretrain,sft,grpo")
    ap.add_argument("--pretrain_steps", type=str, default="0,50,500,1000", help="Comma-separated pretrain steps to measure exact gradient spectra")
    ap.add_argument("--pretrain_warmup", type=int, default=100, help="Linear warmup steps for pretrain probe when max_step >= pretrain_warmup (0 disables)")
    ap.add_argument("--model", type=str, default="Qwen/Qwen3-4B-Base", help="Base model ID or local path for SFT/GRPO probes")
    ap.add_argument("--fineweb_bin", type=str, default=None, help="Path to pretokenized FineWeb-Edu uint16 train.bin")
    ap.add_argument("--math_dir", type=str, default=None, help="Optional Hendrycks MATH directory")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--allow_busy", action="store_true", help="Skip strict idle check")
    args = ap.parse_args()

    if args.math_dir:
        os.environ["SUBPOLAR_MATH_DIR"] = args.math_dir

    host = socket.gethostname()
    excl = {int(x) for x in os.environ.get("SUBPOLAR_EXCLUDED_GPUS", "").replace(",", " ").split() if x.strip().isdigit()}
    if args.gpu in excl:
        raise SystemExit(f"REFUSED: GPU {args.gpu} is excluded via SUBPOLAR_EXCLUDED_GPUS.")

    pre_snap = _query_gpu_snapshot(args.gpu)
    if (not args.allow_busy) and (pre_snap["memory_used_mib"] > 50 or pre_snap["utilization_gpu_pct"] > 0):
        raise SystemExit(f"REFUSED: GPU {args.gpu} is NOT idle before benchmark: {pre_snap}")

    device = _resolve_cuda_device(args.gpu)
    regimes = [r.strip().lower() for r in args.regimes.split(",") if r.strip()]
    out_data: Dict[str, Any] = {
        "env_meta": {
            "hostname": host,
            "gpu_index": args.gpu,
            "gpu_name": torch.cuda.get_device_name(device),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": _git_sha(),
            "pre_nvidia_smi": pre_snap,
        },
        "regimes": {},
    }

    if "pretrain" in regimes:
        out_data["regimes"]["pretrain"] = probe_pretrain_llama60m(
            device,
            seed=args.seed,
            pretrain_steps=args.pretrain_steps,
            pretrain_warmup=args.pretrain_warmup,
            bin_path=args.fineweb_bin,
        )
    if "sft" in regimes:
        out_data["regimes"]["sft"] = probe_sft_qwen3_4b(device, seed=args.seed, model_path=args.model)
    if "grpo" in regimes:
        out_data["regimes"]["grpo"] = probe_grpo_qwen3_4b(device, seed=args.seed, model_path=args.model)

    out_data["env_meta"]["post_nvidia_smi"] = _query_gpu_snapshot(args.gpu)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_data, f, indent=2)
    print(f"[probe_grad_spectrum] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
