#!/usr/bin/env python3
"""Benchmark online RLVR vLLM rollout generation throughput (native BF16 vs Punica LoRA).

Measures generation throughput (tok/s) over DAPO-Math prompts x G=8 rollouts (max_tokens=512)
in isolated vLLM subprocesses:
  - Native BF16 model (SubPolar zero-adapter serving, 0.0 merge drift)
  - vLLM Punica LoRA serving (enable_lora=True, all-linear r=16 and r=64)

For real trained 15-step GRPO FP32->BF16 LoRA merge KL & IS-ratio drift, run:
  python benchmarks/probes/run_spectrum_drift_probes.py --probes lora_drift
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _load_prompts(prompts_jsonl: str, num_prompts: int, offline: bool) -> list[str]:
    p = Path(prompts_jsonl)
    prompts: list[str] = []
    if p.exists():
        with open(p, encoding="utf-8") as f:
            for line in f:
                if len(prompts) >= num_prompts:
                    break
                if not line.strip():
                    continue
                q = json.loads(line)["problem"]
                prompts.append(f"Question: {q}\nAnswer: Let's think step by step.\n")
        return prompts

    if offline:
        raise FileNotFoundError(
            f"Prompts JSONL not found: {p}. Pass --prompts_jsonl or run scripts/data/prepare_community_datasets.py."
        )

    print(f"[bench_vllm_rollout_tax] {p} not found; loading from HuggingFace BytedTsinghua-SIA/DAPO-Math-17k...", flush=True)
    import datasets

    ds = datasets.load_dataset("BytedTsinghua-SIA/DAPO-Math-17k", split="train", streaming=True)
    seen: set[str] = set()
    for row in ds:
        if len(prompts) >= num_prompts:
            break
        prompt_obj = row.get("prompt")
        q = prompt_obj[-1].get("content", "") if isinstance(prompt_obj, list) and prompt_obj else str(prompt_obj)
        q = q.strip()
        if not q or q in seen:
            continue
        seen.add(q)
        prompts.append(f"Question: {q}\nAnswer: Let's think step by step.\n")
    return prompts


def measure_vllm_throughput(
    model_path: str,
    prompts: list[str],
    lora_dir: str | None,
    lora_r: int = 0,
    gpu_mem: float = 0.75,
) -> dict:
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    kw = dict(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem,
        max_model_len=2048,
        trust_remote_code=True,
    )
    if lora_dir is not None:
        kw["enable_lora"] = True
        kw["max_lora_rank"] = max(64, lora_r)

    llm = LLM(**kw)
    req = LoRARequest("rl_adapter", 1, lora_dir) if lora_dir is not None else None
    sp_warm = SamplingParams(n=2, temperature=0.6, top_p=0.95, max_tokens=64, seed=1337)
    llm.generate(prompts[: min(8, len(prompts))], sp_warm, lora_request=req)

    sp = SamplingParams(n=8, temperature=0.6, top_p=0.95, max_tokens=512, ignore_eos=True, seed=1337)
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, lora_request=req)
    dt = time.perf_counter() - t0
    gen_toks = sum(len(o.token_ids) for out in outs for o in out.outputs)
    return dict(
        mode="native_bf16_subpolar" if lora_dir is None else f"vllm_punica_lora_r{lora_r}",
        total_gen_tokens=gen_toks,
        wall_s=round(dt, 3),
        gen_tok_per_s=round(gen_toks / max(dt, 1e-6), 1),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark vLLM rollout throughput: native BF16 vs Punica LoRA.")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Base", help="Local model directory or HuggingFace repo ID.")
    ap.add_argument(
        "--prompts_jsonl",
        default=os.environ.get("SUBPOLAR_DAPO_JSONL", "data/datasets/DAPO-Math-17k/unique_17k.jsonl"),
        help="Path to DAPO-Math JSONL with a 'problem' field (falls back to HF Hub when online).",
    )
    ap.add_argument("--num_prompts", type=int, default=64, help="Number of prompts to roll out (default 64).")
    ap.add_argument("--gpu_mem", type=float, default=0.75, help="vLLM gpu_memory_utilization (default 0.75).")
    ap.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE.")
    ap.add_argument("--out", default="runs/vllm_rollout_tax.json", help="Output JSON path.")
    args = ap.parse_args()

    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    import torch
    import transformers
    from peft import LoraConfig, get_peft_model

    prompts = _load_prompts(args.prompts_jsonl, args.num_prompts, offline=args.offline)
    td = Path(tempfile.mkdtemp(prefix="vllm_lora_bench_"))
    try:
        for r in (16, 64):
            base = transformers.AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cpu")
            lcfg = LoraConfig(
                r=r,
                lora_alpha=r * 2,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                task_type="CAUSAL_LM",
            )
            pm = get_peft_model(base, lcfg)
            pm.save_pretrained(str(td / f"r{r}"))
            del pm, base

        vllm_results: list[dict] = []
        for mode_label, ldir, lrk in [("native", None, 0), ("lora16", str(td / "r16"), 16), ("lora64", str(td / "r64"), 64)]:
            code = (
                "import json, os, socket, sys; "
                "s = socket.socket(); s.bind(('127.0.0.1', 0)); port = s.getsockname()[1]; s.close(); "
                "os.environ['VLLM_PORT'] = str(port); "
                f"sys.path.insert(0, {str(HERE)!r}); "
                "import bench_vllm_rollout_tax as B; "
                f"res = B.measure_vllm_throughput({args.model!r}, {prompts!r}, {ldir!r}, {lrk}, gpu_mem={args.gpu_mem!r}); "
                "print('VLLM_RES:' + json.dumps(res))"
            )
            env = os.environ.copy()
            if args.offline:
                env["HF_HUB_OFFLINE"] = "1"
                env["TRANSFORMERS_OFFLINE"] = "1"
            proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"vLLM subprocess ({mode_label}) failed rc={proc.returncode}:\n"
                    f"STDOUT:\n{proc.stdout[-2000:]}\nSTDERR:\n{proc.stderr[-3000:]}"
                )
            for ln in proc.stdout.splitlines():
                if ln.startswith("VLLM_RES:"):
                    vllm_results.append(json.loads(ln[len("VLLM_RES:") :]))
    finally:
        shutil.rmtree(td, ignore_errors=True)

    native_tps = vllm_results[0]["gen_tok_per_s"]
    for r in vllm_results:
        r["rel_speed_vs_native"] = round(r["gen_tok_per_s"] / max(native_tps, 1e-6), 4)
        r["adapter_tax_pct"] = round((1.0 - r["gen_tok_per_s"] / max(native_tps, 1e-6)) * 100.0, 2)

    out_obj = {"model": args.model, "num_prompts": len(prompts), "vllm_rollout_throughput": vllm_results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(json.dumps(out_obj, indent=2), flush=True)


if __name__ == "__main__":
    main()
