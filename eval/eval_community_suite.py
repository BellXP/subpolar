#!/usr/bin/env python3
"""Unified community evaluation suite for SubPolar pretraining and post-training.

Supports:
  --suite pretrain_zeroshot : 6-task lm_eval zero-shot (hellaswag, arc_easy, arc_challenge, piqa, winogrande, sciq)
  --suite commonsense8      : 8-task commonsense suite (boolq, piqa, social_iqa, hellaswag, winogrande, arc_easy, arc_challenge, openbookqa)
  --suite sft_general       : MMLU (5-shot), IFEval, GSM8K (5-shot)
  --suite rlvr_math5        : vLLM multi-sample 5-benchmark math RLVR suite:
                              MATH-500 (avg@4), AIME24 (avg@16), AIME25 (avg@16), AMC23 (avg@16), OlympiadBench (avg@4)
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RL_DIR = REPO_ROOT / "examples" / "rl"

_vendor_py = os.environ.get("SUBPOLAR_VENDOR_PY", "").strip()
if _vendor_py and Path(_vendor_py).is_dir() and _vendor_py not in sys.path:
    sys.path.insert(0, _vendor_py)

if str(RL_DIR) not in sys.path:
    sys.path.insert(0, str(RL_DIR))


def _enable_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def _load_math_problems_from_jsonl(path: Path) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            obj = json.loads(line)
            if "turns" in obj and "gold" in obj:
                q = obj["turns"][0]
                ans = str(obj["gold"]["answer"])
            else:
                q = obj.get("problem") or obj.get("question")
                ans = str(obj.get("answer") or obj.get("final_answer"))
                if "\\boxed" not in q:
                    q = q.rstrip() + "\nPlease reason step by step, and put your final answer within \\boxed{}."
            items.append({"id": str(obj.get("id", idx)), "prompt": q, "answer": ans})
    return items


def _hf_fallback_math_problems(bname: str) -> list[dict[str, str]]:
    """Fallback loader using HuggingFace datasets when local JSONL files are absent and online."""
    import datasets

    specs = {
        "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem", "answer"),
        "aime24": ("HuggingFaceH4/aime_2024", None, "train", "problem", "answer"),
        "aime25": ("yentinglin/aime_2025", None, "train", "problem", "answer"),
        "amc23": ("math-ai/amc23", None, "test", "question", "answer"),
        "olympiadbench": ("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", "train", "question", "final_answer"),
    }
    if bname not in specs:
        raise FileNotFoundError(f"Unknown math benchmark {bname!r} and no local JSONL provided.")
    repo_id, cfg, split, q_key, a_key = specs[bname]
    ds = datasets.load_dataset(repo_id, cfg, split=split) if cfg else datasets.load_dataset(repo_id, split=split)
    items: list[dict[str, str]] = []
    for idx, row in enumerate(ds):
        q = str(row[q_key]).strip()
        raw_ans = row[a_key]
        if isinstance(raw_ans, list):
            ans = str(raw_ans[0]).strip() if raw_ans else ""
        else:
            ans = str(raw_ans).strip()
        if ans.endswith(".0"):
            ans = ans[:-2]
        if "\\boxed" not in q:
            q = q.rstrip() + "\nPlease reason step by step, and put your final answer within \\boxed{}."
        items.append({"id": str(row.get("id", idx)), "prompt": q, "answer": ans})
    return items


def load_math_problems(bname: str, path: str | Path, offline: bool = False) -> list[dict[str, str]]:
    p = Path(path)
    if p.exists():
        return _load_math_problems_from_jsonl(p)
    if offline:
        raise FileNotFoundError(
            f"Benchmark file not found for {bname}: {p}. "
            "Pass --math_data_dir / --{bname}_jsonl or run scripts/data/prepare_community_datasets.py."
        )
    print(f"[eval_community_suite] {p} not found; falling back to HuggingFace datasets for {bname}...", flush=True)
    return _hf_fallback_math_problems(bname)


def _safe_vllm_gpu_mem(cap: float = 0.75, reserve_gb: float = 0.0) -> float:
    """Choose a vLLM gpu_memory_utilization preserving at least reserve_gb free VRAM."""
    if reserve_gb <= 0.0:
        return cap
    try:
        import torch

        free_b, total_b = torch.cuda.mem_get_info()
        free_gb = free_b / (1024 ** 3)
        total_gb = max(total_b / (1024 ** 3), 1.0)
        safe = (free_gb - reserve_gb) / total_gb
        val = round(max(0.20, min(cap, safe)), 3)
        print(
            f"[eval_community_suite] vLLM mem guard: free={free_gb:.1f}GiB/{total_gb:.1f}GiB -> util={val}",
            flush=True,
        )
        return val
    except Exception:
        return cap


def run_lm_eval_tasks(
    model_path: str,
    tasks: list[str],
    num_fewshot: int = 0,
    batch_size: str = "auto",
    backend: str = "hf",
    apply_chat_template: bool = False,
    gpu_mem: float = 0.75,
    reserve_gb: float = 0.0,
) -> dict:
    import lm_eval

    t0 = time.time()
    if backend == "vllm":
        vllm_util = _safe_vllm_gpu_mem(cap=gpu_mem, reserve_gb=reserve_gb)
        model_args = (
            f"pretrained={model_path},dtype=bfloat16,trust_remote_code=True,"
            f"gpu_memory_utilization={vllm_util},max_model_len=4096"
        )
        res = lm_eval.simple_evaluate(
            model="vllm",
            model_args=model_args,
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size="auto",
            apply_chat_template=apply_chat_template,
        )
    else:
        res = lm_eval.simple_evaluate(
            model="hf",
            model_args=f"pretrained={model_path},dtype=bfloat16,trust_remote_code=True",
            tasks=tasks,
            num_fewshot=num_fewshot,
            batch_size=batch_size,
            apply_chat_template=apply_chat_template,
        )
    scores: dict[str, float] = {}
    for t in tasks:
        tr = res["results"].get(t, {})
        val = tr.get(
            "acc_norm,none",
            tr.get("acc,none", tr.get("exact_match,strict-match", tr.get("prompt_level_strict_acc,none"))),
        )
        if val is not None:
            scores[t] = float(val)
    macro = sum(scores.values()) / max(len(scores), 1)
    return {
        "tasks": scores,
        "macro_avg": macro,
        "elapsed_s": round(time.time() - t0, 1),
        "backend": backend,
        "chat_template": bool(apply_chat_template),
    }


def _run_isolated_subeval(
    model_path: str,
    sub_task: str,
    tmp_out: Path,
    extra_args: list[str],
) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--model",
        model_path,
        "--suite",
        sub_task,
        "--out",
        str(tmp_out),
        *extra_args,
    ]
    subprocess.check_call(cmd)
    data = json.loads(tmp_out.read_text(encoding="utf-8"))
    try:
        tmp_out.unlink()
    except OSError:
        pass
    return data["result"]


def _grade_with_timeout(text: str, gold: str, timeout_s: int = 2) -> float:
    """Guard SymPy symbolic simplification against pathological model LaTeX hangs."""
    import math_grader as MG

    if hasattr(signal, "SIGALRM"):
        class _GradeTimeout(Exception):
            pass

        def _on_alarm(signum, frame):
            raise _GradeTimeout()

        old_handler = signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(timeout_s)
        try:
            return float(MG.grade_response(text, gold)[0])
        except Exception:
            return 0.0
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
    try:
        return float(MG.grade_response(text, gold)[0])
    except Exception:
        return 0.0


def run_rlvr_math5(
    model_path: str,
    *,
    math_data_dir: str,
    overrides: dict[str, str | None],
    offline: bool = False,
    gpu_mem: float = 0.75,
    reserve_gb: float = 0.0,
    max_tokens: int = 3072,
    temperature: float = 0.6,
    top_p: float = 0.95,
) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    vllm_util = _safe_vllm_gpu_mem(cap=gpu_mem, reserve_gb=reserve_gb)
    mdir = Path(math_data_dir)
    data_dir = Path(os.environ.get("SUBPOLAR_DATA_DIR", "data/datasets"))

    def _default_path(bname: str, alt_subpath: str) -> str:
        ov = overrides.get(bname)
        if ov:
            return ov
        cand1 = mdir / f"{bname}.jsonl"
        if cand1.exists():
            return str(cand1)
        cand2 = data_dir / alt_subpath
        if cand2.exists():
            return str(cand2)
        return str(cand1)

    benchmarks = [
        ("math500", _default_path("math500", "math500/test.jsonl"), 4),
        ("aime24", _default_path("aime24", "aime24/test.jsonl"), 16),
        ("aime25", _default_path("aime25", "aime25/test.jsonl"), 16),
        ("amc23", _default_path("amc23", "amc23/test.jsonl"), 16),
        ("olympiadbench", _default_path("olympiadbench", "olympiadbench/test.jsonl"), 4),
    ]
    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    has_chat = bool(getattr(tok, "chat_template", None))

    llm = None
    last_exc = None
    for attempt in range(3):
        time.sleep(3 if attempt == 0 else 10)
        try:
            llm = LLM(
                model=model_path,
                dtype="bfloat16",
                gpu_memory_utilization=vllm_util,
                max_model_len=max_tokens + 1024,
                trust_remote_code=True,
            )
            break
        except Exception as exc:
            last_exc = exc
            print(f"[rlvr_math5] vLLM init attempt {attempt + 1}/3 failed: {exc}", flush=True)
    if llm is None:
        raise last_exc

    summary: dict = {}
    for bname, bpath, n_samples in benchmarks:
        t0 = time.time()
        items = load_math_problems(bname, bpath, offline=offline)
        prompts = []
        for it in items:
            if has_chat:
                prompts.append(
                    tok.apply_chat_template(
                        [{"role": "user", "content": it["prompt"]}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
            else:
                prompts.append(f"Question: {it['prompt']}\nAnswer: Let's think step by step.\n")
        sp = SamplingParams(n=n_samples, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=1337)
        outs = llm.generate(prompts, sp)
        avg_hits = 0.0
        pass_k_hits = 0
        for it, out in zip(items, outs):
            grades = [_grade_with_timeout(o.text, it["answer"], timeout_s=2) for o in out.outputs]
            avg_hits += sum(grades) / len(grades)
            pass_k_hits += 1 if any(g > 0.5 for g in grades) else 0
        summary[bname] = {
            "n_problems": len(items),
            "n_samples": n_samples,
            f"avg@{n_samples}": round(avg_hits / len(items), 4),
            f"pass@{n_samples}": round(pass_k_hits / len(items), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"[rlvr_math5] {bname}: {summary[bname]}", flush=True)
    summary["macro_avg5"] = round(
        sum(v[f"avg@{v['n_samples']}"] for v in summary.values() if isinstance(v, dict)) / len(benchmarks), 4
    )
    summary["sampling"] = {"temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, "seed": 1337}
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Unified community evaluation suite for SubPolar.")
    ap.add_argument("--model", required=True, help="Local model directory or HuggingFace repo ID.")
    ap.add_argument(
        "--suite",
        required=True,
        choices=[
            "pretrain_zeroshot",
            "commonsense8",
            "sft_general",
            "rlvr_math5",
            "_mmlu5",
            "_ifeval_vllm",
            "_gsm8k5_vllm",
        ],
    )
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument("--max_tokens", type=int, default=3072)
    ap.add_argument("--temperature", type=float, default=0.6, help="rlvr_math5 sampling temperature (default 0.6).")
    ap.add_argument("--top_p", type=float, default=0.95, help="rlvr_math5 nucleus top_p (default 0.95).")
    ap.add_argument("--gpu_mem", type=float, default=0.75, help="vLLM gpu_memory_utilization cap (default 0.75).")
    ap.add_argument(
        "--reserve_gb",
        type=float,
        default=0.0,
        help="Optional free VRAM (GiB) to keep untouched when initializing vLLM (default 0.0).",
    )
    ap.add_argument(
        "--math_data_dir",
        default=os.environ.get("SUBPOLAR_MATH_DATA_DIR", "data/math_eval"),
        help="Directory holding {math500,aime24,aime25,amc23,olympiadbench}.jsonl.",
    )
    ap.add_argument("--math500_jsonl", default=None)
    ap.add_argument("--aime24_jsonl", default=None)
    ap.add_argument("--aime25_jsonl", default=None)
    ap.add_argument("--amc23_jsonl", default=None)
    ap.add_argument("--olympiadbench_jsonl", default=None)
    ap.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / HF_DATASETS_OFFLINE.")
    args = ap.parse_args()

    if args.offline:
        _enable_offline_env()

    if args.suite == "pretrain_zeroshot":
        res = run_lm_eval_tasks(
            args.model,
            ["hellaswag", "arc_easy", "arc_challenge", "piqa", "winogrande", "sciq"],
            num_fewshot=0,
        )
    elif args.suite == "commonsense8":
        res = run_lm_eval_tasks(
            args.model,
            ["boolq", "piqa", "social_iqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"],
            num_fewshot=0,
        )
    elif args.suite == "_mmlu5":
        res = run_lm_eval_tasks(args.model, ["mmlu"], num_fewshot=5, backend="hf")
    elif args.suite == "_ifeval_vllm":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        has_chat = bool(getattr(tok, "chat_template", None))
        res = None
        for attempt in range(3):
            time.sleep(3 if attempt == 0 else 10)
            try:
                res = run_lm_eval_tasks(
                    args.model,
                    ["ifeval"],
                    num_fewshot=0,
                    backend="vllm",
                    apply_chat_template=has_chat,
                    gpu_mem=args.gpu_mem,
                    reserve_gb=args.reserve_gb,
                )
                break
            except Exception as exc:
                print(f"[eval_community_suite] vLLM ifeval attempt {attempt + 1}/3 failed ({exc})", flush=True)
        if res is None:
            print("[eval_community_suite] vLLM ifeval fallback to hf after 3 attempts", flush=True)
            res = run_lm_eval_tasks(args.model, ["ifeval"], num_fewshot=0, backend="hf", apply_chat_template=has_chat)
    elif args.suite == "_gsm8k5_vllm":
        res = None
        for attempt in range(3):
            time.sleep(3 if attempt == 0 else 10)
            try:
                res = run_lm_eval_tasks(
                    args.model,
                    ["gsm8k"],
                    num_fewshot=5,
                    backend="vllm",
                    apply_chat_template=False,
                    gpu_mem=args.gpu_mem,
                    reserve_gb=args.reserve_gb,
                )
                break
            except Exception as exc:
                print(f"[eval_community_suite] vLLM gsm8k attempt {attempt + 1}/3 failed ({exc})", flush=True)
        if res is None:
            print("[eval_community_suite] vLLM gsm8k fallback to hf after 3 attempts", flush=True)
            res = run_lm_eval_tasks(args.model, ["gsm8k"], num_fewshot=5, backend="hf", apply_chat_template=False)
    elif args.suite == "sft_general":
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        extra = ["--gpu_mem", str(args.gpu_mem), "--reserve_gb", str(args.reserve_gb)]
        if args.offline:
            extra.append("--offline")
        mmlu = _run_isolated_subeval(args.model, "_mmlu5", out_p.with_suffix(".tmp_mmlu5.json"), extra)
        ifeval = _run_isolated_subeval(args.model, "_ifeval_vllm", out_p.with_suffix(".tmp_ifeval.json"), extra)
        gsm = _run_isolated_subeval(args.model, "_gsm8k5_vllm", out_p.with_suffix(".tmp_gsm8k.json"), extra)
        res = {"mmlu_5shot": mmlu, "ifeval": ifeval, "gsm8k_5shot": gsm}
    elif args.suite == "rlvr_math5":
        overrides = {
            "math500": args.math500_jsonl,
            "aime24": args.aime24_jsonl,
            "aime25": args.aime25_jsonl,
            "amc23": args.amc23_jsonl,
            "olympiadbench": args.olympiadbench_jsonl,
        }
        res = run_rlvr_math5(
            args.model,
            math_data_dir=args.math_data_dir,
            overrides=overrides,
            offline=args.offline,
            gpu_mem=args.gpu_mem,
            reserve_gb=args.reserve_gb,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
    else:
        raise ValueError(args.suite)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": args.model, "suite": args.suite, "result": res}, indent=2))
    print(f"[eval_community_suite] saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
