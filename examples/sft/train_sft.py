#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Qwen3 SFT fair optimizer harness — SubPolar / AdamW / Muon / GaLore / APOLLO and PEFT (LoRA/DoRA/PiSSA).

Key invariants:
- BF16 master weights + FP32-tile decoupled WD + deterministic unbiased BF16 stochastic rounding (no ASLR id(p) seeds).
- Unified parameter partition across all matrix optimizers:
    * Hidden 2D Linear weights (q/k/v/o_proj, gate/up/down_proj): optimized by SubPolar / Muon / GaLore / APOLLO.
    * Auxiliary params (vocab embed_tokens / lm_head + 1D RMSNorms/biases): unified BF16SRAdamW (0.9, 0.999)/1e-6.
- Logs ``state_2d_bytes`` (hidden 2D optimizer state) and ``total_state_bytes`` (hidden 2D + auxiliary vocab/1D state) separately.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as D  # noqa: E402
from drift_tracker import DriftTracker  # noqa: E402
from subpolar.baselines import (  # noqa: E402
    ApolloAdamW,
    Blockwise8bitAdamW,
    FiraAdamW,
    GaLore2AdamW,
    GaLoreAdamW,
    MuonOptimized,
    QuantizedMuon,
    ScaleOptimizer,
)
from subpolar.optim import (  # noqa: E402
    ADAM_BETAS,
    ADAM_EPS,
    BF16SRAdamW,
    FactoredBF16SRAdafactor,
    LayerwiseStepController,
    MultiOpt,
    SubPolar,
    aux_vocab_1d_params,
    build_subpolar_optimizer,
    forward_causal_lm_chunked_ce,
    hidden_2d_modules,
    norm_1d_params,
    resolve_rank,
    vocab_2d_params,
)


def build_optimizer(args, model, hidden):
    hid_params = [m.weight for _, m in hidden]
    name = args.optimizer.lower()
    sr_seed = int(args.seed)
    aux_lr = args.aux_adamw_lr if args.aux_adamw_lr is not None else args.lr
    embed_opt = str(getattr(args, "embed_opt", "adamw")).lower()
    if embed_opt == "adafactor":
        embed_opt = "adafactor_nolr"
    if embed_opt not in ("adamw", "freeze", "subpolar", "adafactor_nolr"):
        raise ValueError(f"Unknown embed_opt: {embed_opt!r}")
    v_lr_opt = getattr(args, "vocab_lr", None)
    v_lr = float(v_lr_opt) if v_lr_opt is not None else float(aux_lr)
    v_rank = int(getattr(args, "vocab_rank", 64))
    v_ssa = float(getattr(args, "vocab_soft_spec_alpha", 0.15))

    if name == "subpolar":
        return build_subpolar_optimizer(
            model,
            rank=args.rank,
            vocab_rank=v_rank,
            lr=args.lr,
            vocab_lr=v_lr,
            aux_lr=aux_lr,
            weight_decay=args.weight_decay,
            beta1=args.beta1,
            soft_spec_alpha=float(getattr(args, "soft_spec_alpha", 0.0)),
            vocab_soft_spec_alpha=v_ssa,
            embed_opt=embed_opt,
            rank_rule=args.rank_rule,
            sft_rms_match=bool(args.sft_rms_match),
            seed=sr_seed,
        )

    if name == "adamw" and embed_opt == "adamw":
        return BF16SRAdamW(
            model.parameters(),
            lr=args.lr,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=sr_seed,
        )

    vocab_opt = None
    if embed_opt == "adamw":
        aux_params = aux_vocab_1d_params(model, hidden)
        aux_opt = (
            BF16SRAdamW(
                aux_params,
                lr=aux_lr,
                betas=ADAM_BETAS,
                eps=ADAM_EPS,
                weight_decay=args.weight_decay,
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=sr_seed + 17,
            )
            if aux_params
            else None
        )
    else:
        v_params = vocab_2d_params(model, hidden, include_frozen=False)
        n1d_params = norm_1d_params(model, hidden, v_params)
        if embed_opt == "freeze":
            for p in v_params:
                p.requires_grad_(False)
        elif embed_opt == "subpolar" and v_params:
            vocab_opt = SubPolar(
                [
                    dict(
                        params=v_params,
                        use_subpolar=True,
                        lr=v_lr,
                        rank=v_rank,
                        rank_rule="fixed",
                        rms_target=0.2,
                        weight_decay=args.weight_decay,
                        beta1=args.beta1,
                        scale_mode="spectral",
                        exploration_alpha=0.05,
                        soft_spec_alpha=v_ssa,
                    )
                ],
                lr=v_lr,
                weight_decay=args.weight_decay,
                seed=sr_seed + 31,
                track_stats=False,
                bf16_state=True,
                wd_in_fp32=True,
                stochastic_rounding=True,
                soft_spec_alpha=v_ssa,
            )
        elif embed_opt == "adafactor_nolr" and v_params:
            vocab_opt = FactoredBF16SRAdafactor(
                v_params,
                lr=v_lr,
                weight_decay=args.weight_decay,
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=sr_seed + 31,
            )
        aux_opt = (
            BF16SRAdamW(
                n1d_params,
                lr=aux_lr,
                betas=ADAM_BETAS,
                eps=ADAM_EPS,
                weight_decay=args.weight_decay,
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=sr_seed + 17,
            )
            if n1d_params
            else None
        )

    if name == "adamw":
        main_opt = BF16SRAdamW(
            hid_params,
            lr=args.lr,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=sr_seed,
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)

    if name == "adamw8bit":
        main_opt = Blockwise8bitAdamW(
            hid_params,
            lr=args.lr,
            betas=ADAM_BETAS,
            eps=ADAM_EPS,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=sr_seed,
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)

    if name in ("muon", "muon8bit"):
        cls = MuonOptimized if name == "muon" else QuantizedMuon
        main_opt = cls(
            lr=args.lr,
            wd=args.weight_decay,
            muon_params=hid_params,
            adamw_params=[],
            momentum=args.muon_momentum,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=sr_seed,
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)

    if name == "scale":
        main_opt = ScaleOptimizer(
            hid_params,
            lr=args.lr,
            weight_decay=args.weight_decay,
            momentum=args.beta1,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=sr_seed,
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)

    if name in ("galore", "galore2", "fira", "apollo", "apollo_mini"):
        is_mini = name == "apollo_mini"
        cls_map = {
            "galore": GaLoreAdamW,
            "galore2": GaLore2AdamW,
            "fira": FiraAdamW,
            "apollo": ApolloAdamW,
            "apollo_mini": ApolloAdamW,
        }
        cls = cls_map[name]
        eff_rank = 1 if is_mini else args.rank
        eff_scale = 128.0 if (is_mini and args.opt_scale == 1.0) else args.opt_scale
        grp = dict(
            params=hid_params,
            rank=eff_rank,
            lr=args.lr,
            weight_decay=args.weight_decay,
            scale=eff_scale,
            update_proj_gap=args.update_proj_gap,
        )
        if name in ("apollo", "apollo_mini"):
            grp["scale_type"] = "tensor" if is_mini else "channel"
            grp["proj"] = "random"
        extra_kw = {"scale_front": True} if is_mini else {}
        main_opt = cls(
            [grp],
            lr=args.lr,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=sr_seed,
            **extra_kw,
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)

    raise SystemExit(f"unknown optimizer {args.optimizer}")


def lr_lambda_cosine(step, total, warmup, min_ratio):
    if step < warmup:
        return step / max(1, warmup)
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def eval_nll(model, batches, device, max_batches=None, chunked_ce: bool = True):
    model.eval()
    tot, n = 0.0, 0
    for bi, batch in enumerate(batches):
        if max_batches is not None and bi >= max_batches:
            break
        input_ids, labels, attn = (x.to(device) for x in batch)
        shift_labels = labels[:, 1:]
        ntok = int((shift_labels != -100).sum())
        if chunked_ce:
            mean_loss = forward_causal_lm_chunked_ce(model, input_ids, attn, labels)
            loss = mean_loss * float(ntok)
        else:
            logits = model(input_ids=input_ids, attention_mask=attn).logits.float()
            shift_logits = logits[:, :-1]
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
        tot += float(loss)
        n += ntok
    model.train()
    return tot / max(n, 1), n


def compute_sft_state_bytes(opt, hid_params):
    """Return (state_2d_bytes, total_state_bytes) separately so hidden-2D and aux vocab/1D state are never conflated."""
    sub_opts = opt.opts if isinstance(opt, MultiOpt) else [opt]
    total = 0
    for o in sub_opts:
        for st in o.state.values():
            if isinstance(st, dict):
                for v in st.values():
                    if torch.is_tensor(v):
                        total += v.numel() * v.element_size()

    if isinstance(opt, MultiOpt):
        if hasattr(opt.main, "get_2d_state_bytes"):
            s2d = int(opt.main.get_2d_state_bytes())
        else:
            s2d = 0
            for st in opt.main.state.values():
                if isinstance(st, dict):
                    for v in st.values():
                        if torch.is_tensor(v):
                            s2d += v.numel() * v.element_size()
    else:
        hid_ids = {id(p) for p in hid_params}
        s2d = 0
        for k, st in opt.state.items():
            if id(k) in hid_ids and isinstance(st, dict):
                for v in st.values():
                    if torch.is_tensor(v):
                        s2d += v.numel() * v.element_size()
    return int(s2d), int(total)


def compute_vocab_state_bytes(opt, vocab_params) -> int:
    """Return persistent optimizer state bytes held on 2D vocab parameters (embed_tokens / lm_head)."""
    vocab_ids = {id(p) for p in vocab_params}
    sub_opts = opt.opts if isinstance(opt, MultiOpt) else [opt]
    total = 0
    seen = set()
    for o in sub_opts:
        for k, st in o.state.items():
            kid = id(k)
            if kid in vocab_ids and kid not in seen and isinstance(st, dict):
                seen.add(kid)
                for v in st.values():
                    if torch.is_tensor(v):
                        total += v.numel() * v.element_size()
    return int(total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base")
    ap.add_argument(
        "--optimizer",
        default="subpolar",
        choices=["adamw", "adamw8bit", "muon", "muon8bit", "subpolar", "galore", "galore2", "apollo", "apollo_mini", "fira", "scale"],
    )
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument(
        "--aux_adamw_lr",
        "--adamw_lr",
        dest="aux_adamw_lr",
        type=float,
        default=None,
        help="Auxiliary AdamW lr for vocab (embed_tokens/lm_head) + 1D params (defaults to --lr)",
    )
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--muon_momentum", type=float, default=0.95)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--rank_rule", default="fixed", choices=["fixed", "parity"])
    ap.add_argument("--soft_spec_alpha", type=float, default=0.0, help="SubPolar opt-in soft spectral exponent in [0,1]")
    ap.add_argument(
        "--embed_opt",
        default="adamw",
        choices=["adamw", "freeze", "subpolar", "adafactor", "adafactor_nolr"],
        help="Optimizer mode for 2D vocab weights (embed_tokens / lm_head)",
    )
    ap.add_argument(
        "--vocab_lr",
        "--embed_lr",
        dest="vocab_lr",
        type=float,
        default=None,
        help="LR for --embed_opt subpolar/adafactor_nolr (default: --aux_adamw_lr)",
    )
    ap.add_argument(
        "--vocab_rank",
        "--embed_rank",
        dest="vocab_rank",
        type=int,
        default=64,
        help="SubPolar rank when --embed_opt subpolar",
    )
    ap.add_argument("--vocab_soft_spec_alpha", type=float, default=0.15, help="Soft spectral alpha when --embed_opt subpolar")
    ap.add_argument(
        "--layerwise_step",
        type=int,
        default=0,
        choices=[0, 1, 2],
        help="Opt-in layer-wise backward hook stepping (0=off, 1=GPU hook, 2=GPU hook + CPU BF16 grad-accum offload)",
    )
    ap.add_argument("--log_drift", type=int, default=0, choices=[0, 1], help="Opt-in CPU-backed 9-matrix drift & update spectrum telemetry")
    ap.add_argument("--chunked_ce", type=int, default=1, choices=[0, 1], help="Use 1024-token chunked checkpointed lm_head CE (1=on, 0=full logits)")
    ap.add_argument("--sft_rms_match", type=int, default=0)
    ap.add_argument("--update_proj_gap", type=int, default=200)
    ap.add_argument("--opt_scale", type=float, default=1.0)
    ap.add_argument("--peft", default="", choices=["", "lora", "dora", "pissa"])
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--lora_alpha", type=int, default=32)
    ap.add_argument("--lora_dropout", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--micro_bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--dataset", default="nemotron_math", choices=["gsm8k", "nemotron_math", "tulu3", "openthoughts", "commonsense170k"])
    ap.add_argument("--data_dir", default=None, help="Optional root datasets directory (overrides SUBPOLAR_DATA_DIR)")
    ap.add_argument("--n_train", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=20)
    ap.add_argument("--eval_math_batches", type=int, default=16)
    ap.add_argument("--eval_gen_batches", type=int, default=8)
    ap.add_argument("--save_ckpt", type=int, default=0)
    ap.add_argument("--run_name", default="sft_dev")
    ap.add_argument("--out_dir", default="runs/sft")
    args = ap.parse_args()
    if args.aux_adamw_lr is None:
        args.aux_adamw_lr = args.lr

    import transformers

    torch.manual_seed(args.seed)
    transformers.set_seed(args.seed)
    device = "cuda"
    run_dir = os.path.join(args.out_dir, args.run_name)
    os.makedirs(run_dir, exist_ok=True)
    mf = open(os.path.join(run_dir, "metrics.jsonl"), "a", encoding="utf-8")

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    D.ensure_chat_template_and_pad(tok)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.to(device)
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
    model.train()

    if args.dataset == "gsm8k":
        gsm = D.load_gsm8k_train()
    elif args.dataset == "nemotron_math":
        gsm = D.load_nemotron_math(n=args.n_train, max_tokens=args.max_len, tok=tok, data_dir=args.data_dir)
    else:
        gsm = D.load_standardized_sft(args.dataset, n=args.n_train, max_tokens=args.max_len, tok=tok, data_dir=args.data_dir)
    gen_texts = D.load_general_nll(n=512, data_dir=args.data_dir)
    rng = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(gsm), generator=rng).tolist()
    eval_math_items = [gsm[i] for i in perm[:256]]
    train_items = [gsm[i] for i in perm[256:]]
    eval_math_batches = [D.collate_sft(tok, eval_math_items[i : i + 4], max_len=args.max_len) for i in range(0, 256, 4)]
    eval_gen_batches = [D.build_general_batch(tok, gen_texts[i : i + 4], max_len=1024) for i in range(0, 256, 4)]

    hidden = hidden_2d_modules(model)
    hid_params = [m.weight for _, m in hidden]
    vocab_all = vocab_2d_params(model, hidden, include_frozen=True)
    n2d = sum(p.numel() for p in hid_params)
    nvoc = sum(p.numel() for p in vocab_all)
    print(
        f"[sft] hidden 2D linear mats: {len(hidden)} = {n2d / 1e9:.3f}B params | "
        f"vocab 2D mats: {len(vocab_all)} = {nvoc / 1e6:.1f}M params | embed_opt={args.embed_opt}",
        flush=True,
    )
    opt = build_optimizer(args, model, hidden)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda_cosine(s, args.steps, args.warmup, args.min_lr_ratio)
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

    def step_batches():
        order = []
        while True:
            if not order:
                order = torch.randperm(len(train_items), generator=rng).tolist()
            b = [train_items[i] for i in order[: args.micro_bs]]
            order = order[args.micro_bs :]
            yield D.collate_sft(tok, b, max_len=args.max_len)

    it = step_batches()
    t0 = time.time()
    torch.cuda.reset_peak_memory_stats()
    rec = {}
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        if layerwise_ctrl is not None:
            layerwise_ctrl.reset_accum()
        closs = 0.0
        for mb_idx in range(args.grad_accum):
            input_ids, labels, attn = (x.to(device) for x in next(it))
            if args.chunked_ce:
                mb_loss = forward_causal_lm_chunked_ce(model, input_ids, attn, labels)
            else:
                mb_loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss
            loss_mb = mb_loss / args.grad_accum
            if layerwise_ctrl is not None:
                with layerwise_ctrl.step_on_backward(mb_idx == args.grad_accum - 1):
                    loss_mb.backward()
            else:
                loss_mb.backward()
            closs += float(mb_loss.detach()) / args.grad_accum
        if layerwise_ctrl is not None:
            gnorm = layerwise_ctrl.pop_grad_norm()
        elif args.grad_clip > 0.0:
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip))
        else:
            gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf")))
        opt.step()
        sched.step()
        drift_rec = drift_tracker.step_end(step, skipped=False) if drift_tracker is not None else None
        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            math_nll, _ = eval_nll(model, eval_math_batches, device, max_batches=args.eval_math_batches, chunked_ce=bool(args.chunked_ce))
            gen_nll, _ = eval_nll(model, eval_gen_batches, device, max_batches=args.eval_gen_batches, chunked_ce=bool(args.chunked_ce))
            s2d_b, tot_b = compute_sft_state_bytes(opt, hid_params)
            voc_b = compute_vocab_state_bytes(opt, vocab_all)
            rec = dict(
                step=step,
                train_loss=closs,
                lr=sched.get_last_lr()[0],
                grad_norm=gnorm,
                math_nll=math_nll,
                gen_nll=gen_nll,
                state_2d_bytes=s2d_b,
                vocab_state_bytes=voc_b,
                total_state_bytes=tot_b,
                peak_gb=torch.cuda.max_memory_allocated() / 1e9,
                wall_s=round(time.time() - t0, 1),
            )
            if drift_rec is not None:
                rec.update(drift_rec)
            mf.write(json.dumps(rec) + "\n")
            mf.flush()
            print(json.dumps(rec), flush=True)
    if layerwise_ctrl is not None:
        layerwise_ctrl.remove()
    if args.save_ckpt:
        ck = os.path.join(run_dir, "ckpt")
        if args.peft:
            model = model.merge_and_unload()
        model.save_pretrained(ck, safe_serialization=True)
        tok.save_pretrained(ck)
    summary = dict(args=vars(args), final=rec, hidden_mats=len(hidden), hidden_params=n2d)
    if drift_tracker is not None:
        summary["final_drift_per_probe"] = drift_tracker.final_summary()
    with open(os.path.join(run_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    mf.close()
    print("[sft] done", flush=True)


if __name__ == "__main__":
    main()
