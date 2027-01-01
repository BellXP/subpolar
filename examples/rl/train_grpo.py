#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Standalone single-GPU GRPO / Dr.GRPO trainer with 100% SubPolar/baseline optimizer parity.

Directly reuses ``examples/sft/train_sft.py``'s exact optimizer factory (SubPolar,
4-mode --embed_opt, BF16SRAdamW, MuonOptimized, GaLore, APOLLO, PEFT LoRA/DoRA/PiSSA)
and state-byte telemetry so SFT and RL/GRPO optimizer comparisons are strictly apples-to-apples.

Default objective: Dr.GRPO (zero-mean per-group advantage without std division + constant
max_new_tokens length normalization + DAPO Clip-Higher [0.20, 0.28], kl_coef=0.0).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

# Prevent dynamic KV-cache rollout fragmentation on large GPUs from starving CUBLAS handle creation
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SFT_DIR = os.path.join(REPO_ROOT, "examples", "sft")
for _p in (HERE, SFT_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as SFT_DATA  # noqa: E402
import math_grader as MG  # noqa: E402
import train_sft as SFT  # noqa: E402
from drift_tracker import DriftTracker  # noqa: E402
from subpolar.optim import LayerwiseStepController  # noqa: E402


def format_grpo_prompt(tok, problem: str, has_native_chat_template: bool) -> str:
    """Format prompt via native chat template if present, else a plain-text completion prompt for pure Base models."""
    if has_native_chat_template:
        return tok.apply_chat_template(
            [{"role": "system", "content": MG.SYSTEM_PROMPT}, {"role": "user", "content": problem}],
            tokenize=False,
            add_generation_prompt=True,
        )
    q = problem.rstrip()
    if "\\boxed" not in q and "Answer:" not in q:
        q = q + "\nPlease reason step by step, and put your final answer within \\boxed{}."
    return f"Question: {q}\nAnswer: Let's think step by step.\n"


def compute_group_advantages(rewards: torch.Tensor, adv_norm: str = "dr_grpo") -> torch.Tensor:
    """Compute per-group GRPO/Dr.GRPO advantages from rewards of shape (P, G)."""
    if rewards.ndim != 2:
        raise ValueError(f"rewards must have shape (P, G), got {tuple(rewards.shape)}")
    mean = rewards.mean(dim=1, keepdim=True)
    centered = rewards - mean
    if adv_norm == "dr_grpo":
        return centered
    if adv_norm == "std":
        std = rewards.std(dim=1, unbiased=False, keepdim=True)
        return torch.where(std > 1e-8, centered / (std + 1e-8), torch.zeros_like(centered))
    raise ValueError(f"Unknown adv_norm: {adv_norm!r}")


def build_response_mask(
    resp_ids: torch.Tensor,
    eos_token_ids: Tuple[int, ...],
    pad_token_id: Optional[int] = None,
) -> torch.Tensor:
    """Return float32 mask (B, T) = 1.0 up to and including the first EOS token, 0.0 strictly after (and 0 on distinct pad)."""
    B, T = resp_ids.shape
    is_eos = torch.zeros((B, T), device=resp_ids.device, dtype=torch.bool)
    for eid in eos_token_ids:
        is_eos |= resp_ids.eq(int(eid))
    # cumsum > 0 marks the first EOS and everything after; shift right by 1 so the first EOS stays masked IN (1.0)
    seen_eos = is_eos.cumsum(dim=1) > 0
    after_eos = torch.zeros_like(seen_eos)
    if T > 1:
        after_eos[:, 1:] = seen_eos[:, :-1]
    valid = ~after_eos
    if pad_token_id is not None and int(pad_token_id) not in eos_token_ids:
        valid &= resp_ids.ne(int(pad_token_id))
    return valid.to(torch.float32)


def gather_token_logprobs_and_entropy(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    chunk_size: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Memory-bounded exact FP32 per-token log-probabilities and entropies for (B, T, V) logits."""
    B, T, _ = logits.shape
    logp_out = torch.empty((B, T), device=logits.device, dtype=torch.float32)
    ent_out = torch.empty((B, T), device=logits.device, dtype=torch.float32)
    for s0 in range(0, T, chunk_size):
        e0 = min(s0 + chunk_size, T)
        lc = logits[:, s0:e0, :].float()
        lsm = F.log_softmax(lc, dim=-1)
        tgt = target_ids[:, s0:e0].unsqueeze(-1)
        logp_out[:, s0:e0] = lsm.gather(dim=-1, index=tgt).squeeze(-1)
        ent_out[:, s0:e0] = -(lsm.exp() * lsm).sum(dim=-1)
        del lc, lsm
    return logp_out, ent_out


def grpo_policy_loss(
    logp: torch.Tensor,
    old_logp: torch.Tensor,
    mask: torch.Tensor,
    adv: torch.Tensor,
    clip_low: float = 0.2,
    clip_high: float = 0.28,
    loss_norm: str = "dr_grpo",
    max_new_tokens: int = 1024,
    ref_logp: Optional[torch.Tensor] = None,
    kl_coef: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute clipped GRPO / Dr.GRPO surrogate loss (+ optional unbiased k3 KL penalty)."""
    log_ratio = (logp - old_logp).clamp(-20.0, 20.0)
    ratio = torch.exp(log_ratio)
    adv_tok = adv.unsqueeze(1)
    surr1 = ratio * adv_tok
    surr2 = ratio.clamp(1.0 - clip_low, 1.0 + clip_high) * adv_tok
    pg_tok = -torch.minimum(surr1, surr2)

    tok_cnt = mask.sum().clamp_min(1.0)
    clipped = (((adv_tok > 0) & (ratio > 1.0 + clip_high)) | ((adv_tok < 0) & (ratio < 1.0 - clip_low))) & (mask > 0.5)
    clip_frac = float(clipped.float().sum().item() / tok_cnt.item())
    approx_kl = float((0.5 * log_ratio.square() * mask).sum().item() / tok_cnt.item())

    kl_val = 0.0
    if kl_coef > 0.0 and ref_logp is not None:
        kl_diff = (ref_logp - logp).clamp(-20.0, 20.0)
        kl_tok = torch.exp(kl_diff) - kl_diff - 1.0
        kl_val = float((kl_tok * mask).sum().item() / tok_cnt.item())
        per_tok = pg_tok + kl_coef * kl_tok
    else:
        per_tok = pg_tok

    if loss_norm == "dr_grpo":
        denom = float(logp.shape[0] * max(1, int(max_new_tokens)))
        loss = (per_tok * mask).sum() / denom
    elif loss_norm == "token":
        loss = (per_tok * mask).sum() / tok_cnt
    elif loss_norm == "seq":
        seq_loss = (per_tok * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        loss = seq_loss.mean()
    else:
        raise ValueError(f"Unknown loss_norm: {loss_norm!r}")

    return loss, dict(clip_frac=clip_frac, approx_kl=approx_kl, kl_ref=kl_val)


@torch.no_grad()
def compute_batch_logprobs(
    model,
    full_ids: torch.Tensor,
    full_attn: torch.Tensor,
    prompt_len: int,
    resp_ids: torch.Tensor,
    micro_bs: int,
    chunk_size: int = 128,
) -> torch.Tensor:
    """Compute stop-grad response token logprobs in micro-batches."""
    B, T_resp = resp_ids.shape
    out = torch.empty((B, T_resp), device=full_ids.device, dtype=torch.float32)
    for s0 in range(0, B, micro_bs):
        e0 = min(s0 + micro_bs, B)
        logits = model(input_ids=full_ids[s0:e0], attention_mask=full_attn[s0:e0]).logits
        resp_logits = logits[:, prompt_len - 1 : prompt_len - 1 + T_resp, :]
        lp, _ = gather_token_logprobs_and_entropy(resp_logits, resp_ids[s0:e0], chunk_size=chunk_size)
        out[s0:e0] = lp
        del logits, resp_logits, lp
    return out


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument("--data_dir", default=None, help="Optional root datasets directory (overrides SUBPOLAR_DATA_DIR)")
    ap.add_argument("--math_dir", default=None, help="Optional Hendrycks MATH directory")
    ap.add_argument("--data_jsonl", default=None, help="Optional standardized RL JSONL (DAPO-Math-17k / DeepMath-103K)")
    ap.add_argument("--min_level", type=int, default=1)
    ap.add_argument("--max_level", type=int, default=5)
    # Optimizer args (exact parity with examples/sft/train_sft.py)
    ap.add_argument("--optimizer", default="subpolar", choices=["adamw", "adamw8bit", "muon", "muon8bit", "subpolar", "galore", "galore2", "apollo", "apollo_mini", "fira", "scale"])
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--aux_adamw_lr", "--adamw_lr", dest="aux_adamw_lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--muon_momentum", type=float, default=0.95)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--rank_rule", default="fixed", choices=["fixed", "parity"])
    ap.add_argument("--soft_spec_alpha", type=float, default=0.0)
    ap.add_argument("--embed_opt", default="adamw", choices=["adamw", "freeze", "subpolar", "adafactor", "adafactor_nolr"])
    ap.add_argument("--vocab_lr", "--embed_lr", dest="vocab_lr", type=float, default=None)
    ap.add_argument("--vocab_rank", "--embed_rank", dest="vocab_rank", type=int, default=64)
    ap.add_argument("--vocab_soft_spec_alpha", type=float, default=0.15)
    ap.add_argument("--layerwise_step", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--log_drift", type=int, default=0, choices=[0, 1])
    ap.add_argument("--sft_rms_match", type=int, default=0)
    ap.add_argument("--update_proj_gap", type=int, default=200)
    ap.add_argument("--opt_scale", type=float, default=1.0)
    ap.add_argument("--peft", default="", choices=["", "lora", "dora", "pissa"])
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    # GRPO / Dr.GRPO hyperparameters
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--warmup", type=int, default=8)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--prompts_per_step", type=int, default=8)
    ap.add_argument("--group_size", type=int, default=8)
    ap.add_argument("--rollout_bs", type=int, default=64)
    ap.add_argument("--train_micro_bs", type=int, default=4)
    ap.add_argument("--ppo_epochs", type=int, default=1)
    ap.add_argument("--max_prompt_len", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--adv_norm", default="dr_grpo", choices=["dr_grpo", "std"])
    ap.add_argument("--loss_norm", default="dr_grpo", choices=["dr_grpo", "token", "seq"])
    ap.add_argument("--clip_low", type=float, default=0.20)
    ap.add_argument("--clip_high", type=float, default=0.28)
    ap.add_argument("--kl_coef", type=float, default=0.0)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--stop_at_step", type=int, default=0, help="If > 0, stop after this step while preserving --steps LR schedule")
    ap.add_argument("--save_ckpt", type=int, default=0)
    ap.add_argument("--run_name", default="grpo_dev")
    ap.add_argument("--out_dir", default="runs/rl")
    args = ap.parse_args(argv)
    if args.math_dir is None:
        if args.data_dir is not None:
            args.math_dir = os.path.join(args.data_dir, "hendrycks_math")
        else:
            args.math_dir = MG.DEFAULT_MATH_DIR
    if args.aux_adamw_lr is None:
        args.aux_adamw_lr = args.lr
    return args


def main():
    args = parse_args()
    import transformers

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    transformers.set_seed(args.seed)
    device = torch.device("cuda")

    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    mf = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    has_native_chat_template = bool(getattr(tok, "chat_template", None))
    SFT_DATA.ensure_chat_template_and_pad(tok)
    print(f"[grpo] has_native_chat_template={has_native_chat_template}", flush=True)
    tok.padding_side = "left"
    eos_ids = [tok.eos_token_id] if tok.eos_token_id is not None else []
    vocab = tok.get_vocab() if hasattr(tok, "get_vocab") else {}
    for special_eos in ("<|im_end|>", "<|eot_id|>"):
        if special_eos in vocab:
            tid = int(vocab[special_eos])
            if tid >= 0 and tid not in eos_ids:
                eos_ids.append(tid)
    eos_tuple = tuple(eos_ids)

    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    if args.peft:
        from peft import LoraConfig, get_peft_model

        kw = {}
        if args.peft == "dora":
            kw["use_dora"] = True
        if args.peft == "pissa":
            kw["init_lora_weights"] = "pissa"
        cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
            **kw,
        )
        model = get_peft_model(model, cfg)
        model.print_trainable_parameters()
        args.optimizer = "adamw"

    ref_model = None
    if args.kl_coef > 0.0:
        ref_model = transformers.AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device).eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    if getattr(args, "data_jsonl", None):
        import re as _re
        train_items = []
        with open(args.data_jsonl, encoding="utf-8") as _fj:
            for _line in _fj:
                _line = _line.strip()
                if not _line:
                    continue
                _row = json.loads(_line)
                _prob = _row.get("problem")
                _ans = _row.get("answer")
                if not _prob or _ans is None or str(_ans).strip() == "":
                    continue
                _lv_raw = _row.get("level", _row.get("level_num", None))
                if _lv_raw is not None and str(_lv_raw).strip() != "":
                    _m = _re.search(r"(\d+)", str(_lv_raw))
                    _lv = int(_m.group(1)) if _m else 0
                    if _lv != 0 and not (args.min_level <= _lv <= args.max_level):
                        continue
                train_items.append({"id": _row.get("id"), "problem": str(_prob), "answer": str(_ans)})
        print(f"[grpo] loaded {len(train_items)} items from {args.data_jsonl}", flush=True)
    else:
        train_items = MG.load_hendrycks_math(
            split="train", min_level=args.min_level, max_level=args.max_level, data_dir=args.math_dir
        )
        print(
            f"[grpo] loaded {len(train_items)} Hendrycks MATH train items (L{args.min_level}-L{args.max_level})",
            flush=True,
        )

    hidden = SFT.hidden_2d_modules(model)
    hid_params = [m.weight for _, m in hidden]
    vocab_all = SFT.vocab_2d_params(model, hidden, include_frozen=True)
    n2d = sum(p.numel() for p in hid_params)
    nvoc = sum(p.numel() for p in vocab_all)
    print(
        f"[grpo] hidden 2D mats: {len(hidden)} = {n2d / 1e9:.3f}B | vocab 2D: {len(vocab_all)} = {nvoc / 1e6:.1f}M | "
        f"opt={args.optimizer} embed_opt={args.embed_opt}",
        flush=True,
    )

    opt = SFT.build_optimizer(args, model, hidden)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: SFT.lr_lambda_cosine(s, args.steps, args.warmup, args.min_lr_ratio)
    )
    layerwise_ctrl = (
        LayerwiseStepController(
            opt,
            max_grad_norm=args.grad_clip,
            offload_grad_accum=(args.layerwise_step == 2),
        )
        if args.layerwise_step > 0
        else None
    )
    drift_tracker = DriftTracker(model) if args.log_drift else None

    rng = random.Random(args.seed)
    order: List[int] = []

    def next_prompts(k: int):
        nonlocal order
        out = []
        while len(out) < k:
            if not order:
                order = list(range(len(train_items)))
                rng.shuffle(order)
            out.append(train_items[order.pop()])
        return out

    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    rec: Dict[str, object] = {}
    reward_hist: List[float] = []
    ent_hist: List[float] = []
    sum_skips = 0

    for step in range(1, args.steps + 1):
        batch_items = next_prompts(args.prompts_per_step)
        prompt_strs = [
            format_grpo_prompt(tok, it["problem"], has_native_chat_template)
            for it in batch_items
        ]
        # Repeat each prompt G times for on-policy group rollouts
        rep_prompts = [s for s in prompt_strs for _ in range(args.group_size)]
        rep_golds = [it["answer"] for it in batch_items for _ in range(args.group_size)]
        enc = tok(
            rep_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_prompt_len,
        )
        prompt_ids = enc["input_ids"].to(device)
        prompt_attn = enc["attention_mask"].to(device)
        prompt_len = int(prompt_ids.shape[1])
        N_tot = int(prompt_ids.shape[0])

        # 1. Batched on-policy rollout (KV-cached eval mode)
        t_roll = time.time()
        model.eval()
        model.gradient_checkpointing_disable()
        model.config.use_cache = True
        gen_chunks: List[torch.Tensor] = []
        max_resp_seen = 0
        with torch.no_grad():
            for s0 in range(0, N_tot, args.rollout_bs):
                e0 = min(s0 + args.rollout_bs, N_tot)
                g_out = model.generate(
                    input_ids=prompt_ids[s0:e0],
                    attention_mask=prompt_attn[s0:e0],
                    max_new_tokens=args.max_new_tokens,
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=list(eos_tuple),
                    use_cache=True,
                )
                resp_only = g_out[:, prompt_len:]
                max_resp_seen = max(max_resp_seen, int(resp_only.shape[1]))
                gen_chunks.append(resp_only)

        # Pad response chunks to common max_resp_seen (at least 1 token)
        T_resp = max(1, max_resp_seen)
        resp_ids = torch.full((N_tot, T_resp), tok.pad_token_id, device=device, dtype=prompt_ids.dtype)
        off = 0
        for ch in gen_chunks:
            b_sz, t_sz = ch.shape
            resp_ids[off : off + b_sz, :t_sz] = ch
            off += b_sz
        del gen_chunks
        torch.cuda.empty_cache()

        resp_mask = build_response_mask(resp_ids, eos_tuple, pad_token_id=tok.pad_token_id)
        resp_texts = tok.batch_decode(resp_ids, skip_special_tokens=True)
        rewards_list: List[float] = []
        boxed_cnt = 0
        for txt, gold in zip(resp_texts, rep_golds):
            r_val, pred = MG.grade_response(txt, gold)
            rewards_list.append(r_val)
            boxed_cnt += int(pred is not None)

        rewards_2d = torch.tensor(rewards_list, device=device, dtype=torch.float32).view(
            args.prompts_per_step, args.group_size
        )
        adv_2d = compute_group_advantages(rewards_2d, adv_norm=args.adv_norm)
        adv_flat = adv_2d.reshape(-1)
        pass_at_1 = float(rewards_2d.mean().item())
        pass_at_k = float((rewards_2d.max(dim=1).values > 0.5).float().mean().item())
        non_degen = float(((rewards_2d.mean(dim=1) > 0.0) & (rewards_2d.mean(dim=1) < 1.0)).float().mean().item())
        mean_resp_len = float(resp_mask.sum(dim=1).mean().item())
        rollout_s = time.time() - t_roll

        # 2. Compute stop-grad old_logp (and optional ref_logp)
        t_upd = time.time()
        full_ids = torch.cat([prompt_ids, resp_ids], dim=1)
        full_attn = torch.cat([prompt_attn, resp_mask.to(prompt_attn.dtype)], dim=1)
        model.config.use_cache = False
        old_logp = compute_batch_logprobs(model, full_ids, full_attn, prompt_len, resp_ids, args.train_micro_bs)
        ref_logp = (
            compute_batch_logprobs(ref_model, full_ids, full_attn, prompt_len, resp_ids, args.train_micro_bs)
            if ref_model is not None
            else None
        )

        # 3. Policy update (skip opt.step() if all groups have zero variance)
        gnorm = 0.0
        loss_val = 0.0
        clip_frac_acc = 0.0
        approx_kl_acc = 0.0
        kl_ref_acc = 0.0
        ent_acc: Optional[float] = None
        skipped_zero = int(float(adv_flat.abs().max().item()) <= 1e-12)

        if not skipped_zero:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.config.use_cache = False
            model.train()
            tot_resp_toks = float(resp_mask.sum().clamp_min(1.0).item())
            for _ep in range(args.ppo_epochs):
                opt.zero_grad(set_to_none=True)
                if layerwise_ctrl is not None:
                    layerwise_ctrl.reset_accum()
                ep_loss = 0.0
                ep_cf, ep_kl, ep_kr, ep_ent = 0.0, 0.0, 0.0, 0.0
                for s0 in range(0, N_tot, args.train_micro_bs):
                    e0 = min(s0 + args.train_micro_bs, N_tot)
                    mb_logits = model(input_ids=full_ids[s0:e0], attention_mask=full_attn[s0:e0]).logits
                    mb_resp_logits = mb_logits[:, prompt_len - 1 : prompt_len - 1 + T_resp, :]
                    mb_logp, mb_ent = gather_token_logprobs_and_entropy(mb_resp_logits, resp_ids[s0:e0])
                    mb_mask = resp_mask[s0:e0]
                    mb_ref = ref_logp[s0:e0] if ref_logp is not None else None
                    mb_loss, st = grpo_policy_loss(
                        mb_logp,
                        old_logp[s0:e0],
                        mb_mask,
                        adv_flat[s0:e0],
                        clip_low=args.clip_low,
                        clip_high=args.clip_high,
                        loss_norm=args.loss_norm,
                        max_new_tokens=args.max_new_tokens,
                        ref_logp=mb_ref,
                        kl_coef=args.kl_coef,
                    )
                    mb_tok_w = float(mb_mask.sum().item()) / tot_resp_toks
                    loss_w = mb_tok_w if args.loss_norm == "token" else ((e0 - s0) / float(N_tot))
                    if layerwise_ctrl is not None:
                        with layerwise_ctrl.step_on_backward(e0 >= N_tot):
                            (mb_loss * loss_w).backward()
                    else:
                        (mb_loss * loss_w).backward()
                    ep_loss += float(mb_loss.detach().item()) * loss_w
                    ep_cf += st["clip_frac"] * mb_tok_w
                    ep_kl += st["approx_kl"] * mb_tok_w
                    ep_kr += st["kl_ref"] * mb_tok_w
                    ep_ent += float((mb_ent.detach() * mb_mask).sum().item()) / tot_resp_toks
                    del mb_logits, mb_resp_logits, mb_logp, mb_ent, mb_loss
                if layerwise_ctrl is not None:
                    gnorm = layerwise_ctrl.pop_grad_norm()
                elif args.grad_clip > 0.0:
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
                else:
                    gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
                opt.step()
                loss_val, clip_frac_acc, approx_kl_acc, kl_ref_acc, ent_acc = ep_loss, ep_cf, ep_kl, ep_kr, ep_ent
            sched.step()
            if ent_acc is not None:
                ent_hist.append(ent_acc)
        else:
            sum_skips += 1

        drift_rec = drift_tracker.step_end(step, skipped=bool(skipped_zero)) if drift_tracker is not None else None
        update_s = time.time() - t_upd
        reward_hist.append(pass_at_1)
        win = reward_hist[-10:]
        s2d_b, tot_b = SFT.compute_sft_state_bytes(opt, hid_params)
        voc_b = SFT.compute_vocab_state_bytes(opt, vocab_all)
        rec = dict(
            step=step,
            lr=sched.get_last_lr()[0],
            reward_mean=round(pass_at_1, 4),
            reward_ma10=round(sum(win) / len(win), 4),
            pass_at_k=round(pass_at_k, 4),
            non_degen=round(non_degen, 4),
            boxed_rate=round(boxed_cnt / max(1, N_tot), 4),
            mean_resp_len=round(mean_resp_len, 1),
            loss=round(loss_val, 6),
            grad_norm=round(gnorm, 4),
            clip_frac=round(clip_frac_acc, 4),
            approx_kl=round(approx_kl_acc, 6),
            kl_ref=round(kl_ref_acc, 6),
            entropy=(round(ent_acc, 4) if ent_acc is not None else None),
            skipped_zero=skipped_zero,
            state_2d_bytes=s2d_b,
            vocab_state_bytes=voc_b,
            total_state_bytes=tot_b,
            peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 4),
            rollout_s=round(rollout_s, 1),
            update_s=round(update_s, 1),
            wall_s=round(time.time() - t0, 1),
        )
        if drift_rec is not None:
            rec.update(drift_rec)
        mf.write(json.dumps(rec) + "\n")
        mf.flush()
        print(json.dumps(rec), flush=True)
        del prompt_ids, prompt_attn, resp_ids, resp_mask, full_ids, full_attn, old_logp, ref_logp
        torch.cuda.empty_cache()
        if args.stop_at_step > 0 and step >= args.stop_at_step:
            break

    if layerwise_ctrl is not None:
        layerwise_ctrl.remove()
    if args.save_ckpt:
        ck = os.path.join(run_dir, "ckpt")
        if args.peft:
            model = model.merge_and_unload()
        model.save_pretrained(ck, safe_serialization=True)
        tok.save_pretrained(ck)

    summary = dict(
        args=vars(args),
        final=rec,
        mean_reward_all=round(sum(reward_hist) / max(1, len(reward_hist)), 4),
        mean_reward_last10=round(sum(reward_hist[-10:]) / max(1, len(reward_hist[-10:])), 4),
        mean_entropy=(round(sum(ent_hist) / len(ent_hist), 4) if ent_hist else None),
        skips=int(sum_skips),
        hidden_mats=len(hidden),
        hidden_params=n2d,
    )
    if drift_tracker is not None:
        summary["final_drift_per_probe"] = drift_tracker.final_summary()
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    mf.close()
    print("[grpo] done", flush=True)


if __name__ == "__main__":
    main()
