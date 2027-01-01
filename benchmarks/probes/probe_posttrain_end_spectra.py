#!/usr/bin/env python3
"""Read-only exact FP32 task-gradient spectrum probe for post-training checkpoints.

Measures exact FP32 gradient singular-value spectra (erank/d_min, srank/d_min,
cumulative energy E_k) without updating weights, across either:
  - OpenThoughts-114k SFT (--sft_ckpt label=path)
  - DAPO-Math-17k Dr.GRPO RLVR (--rlvr_ckpt label=path)

Usage:
  CUDA_VISIBLE_DEVICES=0 python benchmarks/probes/probe_posttrain_end_spectra.py \
    --data_dir "${SUBPOLAR_DATA_DIR}" \
    --dapo_jsonl "${SUBPOLAR_DATA_DIR}/DAPO-Math-17k/unique_17k.jsonl" \
    --sft_ckpt base@0=Qwen/Qwen3-4B-Base \
    --rlvr_ckpt base@0=Qwen/Qwen3-4B-Base \
    --out ./runs/systems/probes/posttrain_end_spectra.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
for _p in (REPO, REPO / "examples" / "pretrain", REPO / "examples" / "sft", REPO / "examples" / "rl", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def measure_sft_readonly(
    ckpt_dir: str,
    data_dir: str,
    dev: Any,
    seed: int = 1337,
    n_batches: int = 4,
) -> Dict[str, Any]:
    import torch
    import transformers
    import data as SFT_DATA
    from drift_tracker import select_probe_modules
    from run_spectrum_drift_probes import _aggregate_step_spectra, _cleanup_cuda, analyze_probe_gradients
    from subpolar.optim import forward_causal_lm_chunked_ce

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok = transformers.AutoTokenizer.from_pretrained(ckpt_dir)
    SFT_DATA.ensure_chat_template_and_pad(tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.to(dev).train()
    probes = select_probe_modules(model)
    items = SFT_DATA.load_standardized_sft("openthoughts", n=512, max_tokens=2048, tok=tok, data_dir=data_dir)
    perm = torch.randperm(len(items), generator=torch.Generator().manual_seed(seed)).tolist()
    pos, steps = 0, []
    for b_idx in range(1, n_batches + 1):
        model.zero_grad(set_to_none=True)
        closs = 0.0
        for _ in range(16):
            b_it = [items[perm[(pos + i) % len(perm)]] for i in range(2)]
            pos += 2
            ids, lab, attn = (x.to(dev) for x in SFT_DATA.collate_sft(tok, b_it, max_len=2048))
            loss = forward_causal_lm_chunked_ce(model, ids, attn, lab, chunk_tokens=1024)
            (loss / 16.0).backward()
            closs += float(loss.detach().item()) / 16.0
            del ids, lab, attn, loss
        sp = analyze_probe_gradients(probes)
        sp["batch_idx"] = b_idx
        sp["loss"] = round(closs, 6)
        steps.append(sp)
        model.zero_grad(set_to_none=True)
    out = _aggregate_step_spectra(steps)
    del model, probes
    _cleanup_cuda()
    return out


def measure_grpo_readonly(
    ckpt_dir: str,
    dapo_jsonl: str,
    dev: Any,
    seed: int = 1337,
    target_steps: int = 4,
) -> Dict[str, Any]:
    import torch
    import transformers
    import math_grader as MG
    import train_grpo as TG
    from drift_tracker import select_probe_modules
    from run_spectrum_drift_probes import (
        _aggregate_step_spectra,
        _cleanup_cuda,
        _load_dapo_items,
        _setup_grpo_tok,
        analyze_probe_gradients,
    )

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    tok, has_chat, eos_tuple = _setup_grpo_tok(ckpt_dir)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        ckpt_dir, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(dev)
    probes = select_probe_modules(model)
    train_items = _load_dapo_items(dapo_jsonl)
    P, G, max_new, r_bs, mb_sz = 8, 8, 1024, 32, 2
    rng = random.Random(seed)
    order = list(range(len(train_items)))
    rng.shuffle(order)
    steps: List[Dict[str, Any]] = []
    attempts = 0
    while len(steps) < target_steps and attempts < 20:
        attempts += 1
        if len(order) < P:
            order = list(range(len(train_items)))
            rng.shuffle(order)
        b_it = [train_items[order.pop()] for _ in range(P)]
        rep_p = [TG.format_grpo_prompt(tok, it["problem"], has_chat) for it in b_it for _ in range(G)]
        rep_g = [it["answer"] for it in b_it for _ in range(G)]
        enc = tok(rep_p, return_tensors="pt", padding=True, truncation=True, max_length=512)
        p_ids, p_attn = enc["input_ids"].to(dev), enc["attention_mask"].to(dev)
        p_len, N_tot = int(p_ids.shape[1]), int(p_ids.shape[0])
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        chunks, max_r = [], 0
        with torch.no_grad():
            for s0 in range(0, N_tot, r_bs):
                e0 = min(s0 + r_bs, N_tot)
                go = model.generate(
                    input_ids=p_ids[s0:e0],
                    attention_mask=p_attn[s0:e0],
                    max_new_tokens=max_new,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(eos_tuple),
                    use_cache=True,
                )
                ro = go[:, p_len:]
                max_r = max(max_r, int(ro.shape[1]))
                chunks.append(ro)
        T_r = max(1, max_r)
        r_ids = torch.full((N_tot, T_r), tok.pad_token_id, device=dev, dtype=p_ids.dtype)
        off = 0
        for ch in chunks:
            r_ids[off : off + ch.shape[0], : ch.shape[1]] = ch
            off += ch.shape[0]
        del chunks
        torch.cuda.empty_cache()
        r_mask = TG.build_response_mask(r_ids, eos_tuple, pad_token_id=tok.pad_token_id)
        rew = torch.tensor(
            [MG.grade_response(t, g)[0] for t, g in zip(tok.batch_decode(r_ids, skip_special_tokens=True), rep_g)],
            device=dev,
            dtype=torch.float32,
        ).view(P, G)
        adv = TG.compute_group_advantages(rew, adv_norm="dr_grpo").reshape(-1)
        if float(adv.abs().max().item()) <= 1e-12:
            del p_ids, p_attn, r_ids, r_mask
            torch.cuda.empty_cache()
            continue
        f_ids = torch.cat([p_ids, r_ids], dim=1)
        f_attn = torch.cat([p_attn, r_mask.to(p_attn.dtype)], dim=1)
        model.config.use_cache = False
        old_lp = TG.compute_batch_logprobs(model, f_ids, f_attn, p_len, r_ids, mb_sz)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
        model.zero_grad(set_to_none=True)
        for s0 in range(0, N_tot, mb_sz):
            e0 = min(s0 + mb_sz, N_tot)
            lg = model(input_ids=f_ids[s0:e0], attention_mask=f_attn[s0:e0]).logits[
                :, p_len - 1 : p_len - 1 + T_r, :
            ]
            lp, _ = TG.gather_token_logprobs_and_entropy(lg, r_ids[s0:e0])
            mbl, _ = TG.grpo_policy_loss(
                lp,
                old_lp[s0:e0],
                r_mask[s0:e0],
                adv[s0:e0],
                clip_low=0.20,
                clip_high=0.28,
                loss_norm="dr_grpo",
                max_new_tokens=max_new,
            )
            (mbl * ((e0 - s0) / float(N_tot))).backward()
            del lg, lp, mbl
        sp = analyze_probe_gradients(probes)
        sp["attempt"] = attempts
        sp["reward_mean"] = round(float(rew.mean().item()), 4)
        steps.append(sp)
        model.zero_grad(set_to_none=True)
        del p_ids, p_attn, r_ids, r_mask, f_ids, f_attn, old_lp
        torch.cuda.empty_cache()
    out = _aggregate_step_spectra(steps)
    out["rollout_attempts"] = attempts
    del model, probes
    _cleanup_cuda()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Read-only exact FP32 task-gradient probe for post-training checkpoints.")
    ap.add_argument("--sft_ckpt", action="append", default=[], help="SFT checkpoint as label=path (repeatable).")
    ap.add_argument("--rlvr_ckpt", action="append", default=[], help="RLVR checkpoint as label=path (repeatable).")
    ap.add_argument(
        "--data_dir",
        default=os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"),
        help="Root directory containing standardized SFT/RLVR datasets.",
    )
    ap.add_argument(
        "--dapo_jsonl",
        default=None,
        help="Path to DAPO-Math-17k unique_17k.jsonl (defaults to <data_dir>/DAPO-Math-17k/unique_17k.jsonl).",
    )
    ap.add_argument("--gpu", type=int, default=None, help="Optional CUDA GPU index.")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", required=True, help="Output JSON path.")
    args = ap.parse_args()

    if not args.sft_ckpt and not args.rlvr_ckpt:
        ap.error("Provide at least one --sft_ckpt or --rlvr_ckpt (label=path).")

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for task-gradient probing.")
    if args.gpu is not None and not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        torch.cuda.set_device(args.gpu)
        dev = torch.device(f"cuda:{args.gpu}")
    else:
        dev = torch.device("cuda:0")

    dapo_jsonl = args.dapo_jsonl or str(Path(args.data_dir) / "DAPO-Math-17k" / "unique_17k.jsonl")
    res: Dict[str, Any] = {"sft_openthoughts_grad": {}, "rlvr_dapo_grad": {}}

    for spec in args.sft_ckpt:
        label, path_str = spec.split("=", 1)
        res["sft_openthoughts_grad"][label] = measure_sft_readonly(path_str, args.data_dir, dev, seed=args.seed)
    for spec in args.rlvr_ckpt:
        label, path_str = spec.split("=", 1)
        res["rlvr_dapo_grad"][label] = measure_grpo_readonly(path_str, dapo_jsonl, dev, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    print(f"[probe_posttrain] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
