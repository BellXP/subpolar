#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""vLLM full GSM8K evaluator (1,319 problems, greedy) + general-domain NLL (Dolmino held-out).

Usage: python eval_gsm8k.py --model <ckpt_or_base> --out <json> [--n 1319] [--gpu_mem 0.65]
- Prompts use the tokenizer chat template generation prompt matching SFT training.
- EM extraction reads the number after '#### N', falling back to the final numeric span (data.extract_pred).
- Pass a base model directory directly to measure the step-0 baseline.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import data as D  # noqa: E402

MMLU_SUBJECTS = ["abstract_algebra", "anatomy", "astronomy", "business_ethics", "clinical_knowledge",
                 "college_biology", "college_chemistry", "college_computer_science", "college_mathematics",
                 "college_medicine", "college_physics", "computer_security", "conceptual_physics",
                 "econometrics", "electrical_engineering", "elementary_mathematics", "formal_logic",
                 "global_facts", "high_school_biology", "high_school_chemistry", "high_school_computer_science",
                 "high_school_european_history", "high_school_geography", "high_school_government_and_politics",
                 "high_school_macroeconomics", "high_school_mathematics", "high_school_microeconomics",
                 "high_school_physics", "high_school_psychology", "high_school_statistics", "high_school_us_history",
                 "high_school_world_history", "human_aging", "human_sexuality", "international_law", "jurisprudence",
                 "logical_fallacies", "machine_learning", "management", "marketing", "medical_genetics", "miscellaneous",
                 "moral_disputes", "moral_scenarios", "nutrition", "philosophy", "prehistory", "professional_accounting",
                 "professional_law", "professional_medicine", "professional_psychology", "public_relations",
                 "security_studies", "sociology", "virology", "world_religions"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=1319)
    ap.add_argument("--max_tokens", type=int, default=640)
    ap.add_argument("--gpu_mem", type=float, default=0.65)
    ap.add_argument("--data_dir", default=None, help="Optional root datasets directory (overrides SUBPOLAR_DATA_DIR)")
    ap.add_argument("--gen_nll", type=int, default=1, help="1 = also compute general-domain NLL (HF forward pass)")
    ap.add_argument("--gen_nll_batches", type=int, default=64)
    ap.add_argument("--mmlu", type=int, default=0, help="1 = also run MMLU 5-shot (lm_eval hf backend, 56 subjects)")
    args = ap.parse_args()

    import transformers
    from vllm import LLM, SamplingParams

    tok = transformers.AutoTokenizer.from_pretrained(args.model)
    test = D.load_gsm8k_test(data_dir=args.data_dir)[: args.n]
    prompts = [tok.apply_chat_template([{"role": "user", "content": t["question"]}], tokenize=False,
                                       add_generation_prompt=True) for t in test]
    t0 = time.time()
    llm = LLM(model=args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem, max_model_len=2048,
              enforce_eager=False, seed=1337)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, stop=["<|im_end|>"])
    outs = llm.generate(prompts, sp)
    correct, n_tok = 0, 0
    records = []
    for t, o in zip(test, outs):
        text = o.outputs[0].text
        pred, gold = D.extract_pred(text), D.extract_gold(t["answer"])
        ok = D.em(pred, gold)
        correct += ok
        n_tok += len(o.outputs[0].token_ids)
        records.append(dict(pred=pred, gold=gold, ok=ok, n_tok=len(o.outputs[0].token_ids)))
    res = dict(model=args.model, n=len(test), em=correct / len(test), correct=correct,
               avg_gen_tokens=n_tok / len(test), wall_s=round(time.time() - t0, 1))
    print(json.dumps(res), flush=True)
    del llm
    if args.gen_nll:
        import torch
        import torch.nn.functional as F

        # General-domain NLL: HF forward pass over held-out Dolmino batches (bs 4, 1024 tok)
        gen_texts = D.load_general_nll(n=512, data_dir=args.data_dir)
        model = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                                  attn_implementation="sdpa").cuda().eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for i in range(0, min(4 * args.gen_nll_batches, len(gen_texts)), 4):
                ids, labels, attn = (x.cuda() for x in D.build_general_batch(tok, gen_texts[i:i + 4], max_len=1024))
                logits = model(input_ids=ids, attention_mask=attn).logits.float()
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1),
                                       ignore_index=-100, reduction="sum")
                tot += float(loss)
                n += int((labels[:, 1:] != -100).sum())
        res["gen_nll"] = tot / max(n, 1)
        res["gen_nll_tokens"] = n
        print(json.dumps(dict(gen_nll=res["gen_nll"], tokens=n)), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(dict(summary=res, records=records), f)
    print("[eval] wrote", args.out, flush=True)
    if args.mmlu:
        if "model" in dir():
            del model
        torch.cuda.empty_cache()
        import lm_eval
        from lm_eval.api.registry import get_model

        tasks = ["mmlu_" + s for s in MMLU_SUBJECTS]
        lm = get_model("hf").create_from_arg_string(
            f"pretrained={args.model},dtype=bfloat16,parallelize=False", {})
        tm = lm_eval.simple_evaluate(model=lm, tasks=tasks, num_fewshot=5, batch_size="auto:4",
                                     random_seed=1337, numpy_random_seed=1337, torch_random_seed=1337)
        accs = [tm["results"][t]["acc,none"] for t in tasks]
        res["mmlu_acc"] = sum(accs) / len(accs)
        res["mmlu_n_tasks"] = len(accs)
        print(json.dumps(dict(mmlu_acc=res["mmlu_acc"], n=len(accs))), flush=True)
        with open(args.out, "w") as f:
            json.dump(dict(summary=res, records=records), f)
        print("[eval] mmlu added", flush=True)


if __name__ == "__main__":
    main()
