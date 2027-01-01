#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""vLLM MATH-500 (+ optional GSM8K 1,319 + 56-subject MMLU) evaluator for SubPolar Stage C RL/GRPO.

Usage:
  CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python examples/rl/eval_math.py \
    --model <ckpt_or_base> --out <out.json> [--n_math 500] [--gsm8k 1] [--mmlu 1] [--gpu_mem 0.65]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
SFT_DIR = os.path.join(REPO_ROOT, "examples", "sft")
for _p in (HERE, SFT_DIR, REPO_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import data as SFT_D  # noqa: E402
import math_grader as MG  # noqa: E402
from eval_gsm8k import MMLU_SUBJECTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_dir", default=None, help="Optional root datasets directory (overrides SUBPOLAR_DATA_DIR)")
    ap.add_argument("--math_dir", default=None, help="Optional Hendrycks MATH directory")
    ap.add_argument("--n_math", type=int, default=500)
    ap.add_argument("--math_seed", type=int, default=42)
    ap.add_argument("--max_tokens", type=int, default=1536)
    ap.add_argument("--gpu_mem", type=float, default=0.65)
    ap.add_argument("--gsm8k", type=int, default=1, help="1 = also evaluate full 1,319-problem GSM8K EM")
    ap.add_argument("--mmlu", type=int, default=0, help="1 = also run 56-subject MMLU 5-shot (lm_eval hf)")
    args = ap.parse_args()

    import torch
    import transformers
    from vllm import LLM, SamplingParams

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    math_dir = args.math_dir or (os.path.join(args.data_dir, "hendrycks_math") if args.data_dir else MG.DEFAULT_MATH_DIR)
    math_items = MG.load_math500_stratified(n=args.n_math, seed=args.math_seed, data_dir=math_dir)
    math_prompts = [
        tok.apply_chat_template(
            [{"role": "system", "content": MG.SYSTEM_PROMPT}, {"role": "user", "content": it["problem"]}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for it in math_items
    ]

    t0 = time.time()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=2560,
        enforce_eager=False,
        seed=1337,
    )
    sp_math = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, stop=["<|im_end|>"])
    math_outs = llm.generate(math_prompts, sp_math)

    correct, boxed_cnt, n_tok = 0, 0, 0
    by_level_ok = collections.Counter()
    by_level_tot = collections.Counter()
    math_records = []
    for it, o in zip(math_items, math_outs):
        text = o.outputs[0].text
        rew, pred = MG.grade_response(text, it["answer"])
        ok = int(rew > 0.5)
        correct += ok
        boxed_cnt += int(pred is not None)
        n_tok += len(o.outputs[0].token_ids)
        lv = f"L{it['level_num']}"
        by_level_ok[lv] += ok
        by_level_tot[lv] += 1
        math_records.append(
            dict(
                subject=it["subject"],
                level=lv,
                pred=pred,
                gold=it["answer"],
                ok=ok,
                n_tok=len(o.outputs[0].token_ids),
            )
        )

    res = dict(
        model=args.model,
        math_n=len(math_items),
        math_em=correct / len(math_items),
        math_correct=correct,
        math_boxed_rate=boxed_cnt / len(math_items),
        math_avg_tokens=n_tok / len(math_items),
        math_by_level={lv: round(by_level_ok[lv] / by_level_tot[lv], 4) for lv in sorted(by_level_tot)},
        math_wall_s=round(time.time() - t0, 1),
    )
    print(json.dumps(res), flush=True)

    gsm_records = []
    if args.gsm8k:
        t1 = time.time()
        gsm_test = SFT_D.load_gsm8k_test(data_dir=args.data_dir)
        gsm_prompts = [
            tok.apply_chat_template([{"role": "user", "content": t["question"]}], tokenize=False, add_generation_prompt=True)
            for t in gsm_test
        ]
        sp_gsm = SamplingParams(temperature=0.0, max_tokens=640, stop=["<|im_end|>"])
        gsm_outs = llm.generate(gsm_prompts, sp_gsm)
        g_ok, g_tok = 0, 0
        for t, o in zip(gsm_test, gsm_outs):
            pred, gold = SFT_D.extract_pred(o.outputs[0].text), SFT_D.extract_gold(t["answer"])
            ok = int(SFT_D.em(pred, gold))
            g_ok += ok
            g_tok += len(o.outputs[0].token_ids)
            gsm_records.append(dict(pred=pred, gold=gold, ok=ok, n_tok=len(o.outputs[0].token_ids)))
        res["gsm8k_n"] = len(gsm_test)
        res["gsm8k_em"] = g_ok / len(gsm_test)
        res["gsm8k_correct"] = g_ok
        res["gsm8k_avg_tokens"] = g_tok / len(gsm_test)
        res["gsm8k_wall_s"] = round(time.time() - t1, 1)
        print(json.dumps(dict(gsm8k_em=res["gsm8k_em"], gsm8k_correct=g_ok)), flush=True)

    del llm
    torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(dict(summary=res, math_records=math_records, gsm8k_records=gsm_records), f)
    print("[eval_math] wrote", args.out, flush=True)

    if args.mmlu:
        import lm_eval
        from lm_eval.api.registry import get_model

        tasks = ["mmlu_" + s for s in MMLU_SUBJECTS]
        lm = get_model("hf").create_from_arg_string(
            f"pretrained={args.model},dtype=bfloat16,parallelize=False", {}
        )
        tm = lm_eval.simple_evaluate(
            model=lm,
            tasks=tasks,
            num_fewshot=5,
            batch_size="auto:4",
            random_seed=1337,
            numpy_random_seed=1337,
            torch_random_seed=1337,
        )
        accs = [tm["results"][t]["acc,none"] for t in tasks]
        res["mmlu_acc"] = sum(accs) / len(accs)
        res["mmlu_n_tasks"] = len(accs)
        print(json.dumps(dict(mmlu_acc=res["mmlu_acc"], n=len(accs))), flush=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(dict(summary=res, math_records=math_records, gsm8k_records=gsm_records), f)
        print("[eval_math] mmlu added", flush=True)


if __name__ == "__main__":
    main()
