#!/usr/bin/env python3
"""End-to-end single-GPU peak VRAM & throughput systems matrix for SubPolar.

Runs every (Model, SeqLen, Optimizer/Mode) cell in an isolated fresh Python subprocess on an idle GPU
so PyTorch CUDA allocator peak stats (max_memory_allocated / max_memory_reserved) are uncontaminated.

Covers:
  1. Matrix A (BS=1, BF16, grad-ckpt + chunked-CE across Models x SeqLen {1024, 2048, 4096}):
     Models: Llama-3.2-3B (tied 128k), Qwen3-4B-Base (tied 152k), Llama-3.1-8B (untied 128k),
             Qwen3-8B-Base (untied 152k), Qwen3-14B-Base (from_config, untied 152k)
     Methods: AdamW (FP32 state), 8-bit AdamW, Muon (BF16 state), 8-bit Muon (FP8 state),
              APOLLO (r=64), All-Linear LoRA (r=16), All-Linear LoRA (r=256),
              SubPolar (r=64, Voc-64, lw=1), SubPolar (r=8, Voc-16, lw=1)
  2. Matrix B (Layerwise hook & throughput ablation on Qwen3-4B-Base & Qwen3-8B-Base):
     Compares Dense-CE vs Chunked-CE, lw=0 vs lw=1 vs lw=2-async, plus hard VRAM cap tests (24 / 48 GiB).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

DEFAULT_MODELS: dict[str, tuple[str, bool]] = {
    "Llama-3.2-3B": ("meta-llama/Llama-3.2-3B", False),
    "Qwen3-4B-Base": ("Qwen/Qwen3-4B-Base", False),
    "Llama-3.1-8B": ("meta-llama/Llama-3.1-8B", False),
    "Qwen3-8B-Base": ("Qwen/Qwen3-8B-Base", False),
    "Qwen3-14B-Base": ("Qwen/Qwen3-14B-Base", True),
}


def resolve_model_path(name: str, hf_id: str, from_config: bool, model_root: str | None) -> str:
    if model_root:
        root = Path(model_root)
        candidates = [root / f"{name}-config", root / name] if from_config else [root / name]
        for cand in candidates:
            if cand.exists():
                return str(cand)
    return hf_id


def check_idle_gpu(gpu: int, max_idle_mib: int = 2000) -> None:
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-i", str(gpu)],
        text=True,
    ).strip()
    mem_s, util_s = [x.strip() for x in smi.split(",")]
    if int(mem_s) > max_idle_mib:
        raise RuntimeError(f"GPU {gpu} is NOT idle: {mem_s} MiB used (> {max_idle_mib} MiB), {util_s}% util")


WORKER_CODE = r'''
import json, os, sys, time
import torch
import transformers
from peft import LoraConfig, get_peft_model

cfg = json.loads(sys.argv[1])
repo_root = cfg["repo_root"]
sys.path.insert(0, repo_root)
sys.path.insert(0, os.path.join(repo_root, "examples", "sft"))
import train_sft as SFT
from subpolar.optim import LayerwiseStepController, hidden_2d_modules, summarize_state_bytes
from subpolar.optim.chunked_ce import forward_causal_lm_chunked_ce

if cfg.get("hard_cap_gib", 0) > 0:
    total_gib = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    frac = min(0.99, float(cfg["hard_cap_gib"]) / total_gib)
    torch.cuda.set_per_process_memory_fraction(frac, 0)

torch.manual_seed(1337)
device = "cuda:0"
model_path = cfg["model_path"]
from_config = bool(cfg["from_config"])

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

peft_mode = cfg.get("peft", "")
if peft_mode:
    lcfg = LoraConfig(
        r=int(cfg["lora_r"]),
        lora_alpha=int(cfg["lora_r"]) * 2,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
        use_dora=(peft_mode == "dora"),
    )
    model = get_peft_model(model, lcfg)

model.train()
weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())

class DummyArgs:
    pass

a = DummyArgs()
a.optimizer = "adamw" if peft_mode else cfg["optimizer"]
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
a.embed_opt = cfg.get("embed_opt", "adamw")
a.sft_rms_match = 0
a.update_proj_gap = 200
a.opt_scale = 1.0
a.seed = 1337

hidden = hidden_2d_modules(model, trainable_only=True)
opt = SFT.build_optimizer(a, model, hidden)
lw_mode = int(cfg.get("lw", 0))
lw_ctrl = (
    LayerwiseStepController(opt, max_grad_norm=1.0, offload_grad_accum=(lw_mode == 2))
    if lw_mode > 0 else None
)

B = int(cfg.get("micro_bs", 1))
L = int(cfg["seq_len"])
GA = int(cfg.get("ga", 1))
use_chunked = bool(cfg.get("chunked_ce", True))
V = int(model.config.vocab_size)
warmup_steps = int(cfg.get("warmup_steps", 2))
measure_steps = int(cfg.get("measure_steps", 4))

input_ids = torch.randint(0, V, (B, L), device=device, dtype=torch.long)
attn = torch.ones_like(input_ids)
labels = input_ids.clone()

def run_one_step():
    opt.zero_grad(set_to_none=True)
    if lw_ctrl is not None:
        lw_ctrl.reset_accum()
    for mb in range(GA):
        if use_chunked:
            loss = forward_causal_lm_chunked_ce(model, input_ids, attn, labels, chunk_tokens=1024) / GA
        else:
            loss = model(input_ids=input_ids, attention_mask=attn, labels=labels).loss / GA
        if lw_ctrl is not None:
            with lw_ctrl.step_on_backward(mb == GA - 1):
                loss.backward()
        else:
            loss.backward()
    if lw_ctrl is not None:
        lw_ctrl.pop_grad_norm()
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
tok_per_step = B * L * GA
tok_s = (tok_per_step * measure_steps) / max(dt, 1e-6)

if lw_ctrl is not None:
    lw_ctrl.remove()

out = dict(
    status="OK",
    weight_gib=round(weight_bytes / (1024 ** 3), 3),
    state_2d_mib=round(sb["state_2d_bytes"] / (1024 ** 2), 2),
    vocab_state_mib=round(sb["vocab_state_bytes"] / (1024 ** 2), 2),
    total_state_gib=round(sb["total_state_bytes"] / (1024 ** 3), 4),
    peak_alloc_gib=round(peak_alloc_gib, 3),
    peak_alloc_gb=round(peak_alloc_gb, 3),
    peak_reserved_gib=round(peak_res_gib, 3),
    step_s=round(dt / measure_steps, 4),
    tok_s=round(tok_s, 1),
    fits_24gb=(peak_alloc_gb <= 24.0),
    fits_48gb=(peak_alloc_gb <= 48.0),
    fits_80gb=(peak_alloc_gb <= 80.0),
    fits_24gib_res=(peak_res_gib <= 24.0),
    fits_48gib_res=(peak_res_gib <= 48.0),
    fits_80gib_res=(peak_res_gib <= 80.0),
)
print("RESULT_JSON:" + json.dumps(out), flush=True)
'''


def run_cell(gpu: int, cell: dict, python_exe: str, offline: bool) -> dict:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
    payload = dict(cell)
    payload["repo_root"] = str(REPO)
    t0 = time.time()
    proc = subprocess.run(
        [python_exe, "-c", WORKER_CODE, json.dumps(payload)],
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            res = json.loads(line[len("RESULT_JSON:") :])
            res["wall_cell_s"] = round(time.time() - t0, 1)
            return res
    err = (proc.stderr or proc.stdout or "")[-400:]
    if "OutOfMemoryError" in err or "CUDA out of memory" in err:
        return {"status": "OOM", "error": "CUDA OutOfMemoryError", "wall_cell_s": round(time.time() - t0, 1)}
    return {"status": "ERROR", "error": err, "wall_cell_s": round(time.time() - t0, 1)}


def build_cells(mode: str, selected_models: list[str] | None, model_root: str | None) -> list[dict]:
    methods_main = [
        ("AdamW", dict(optimizer="adamw", embed_opt="adamw", lw=0)),
        ("AdamW-8bit", dict(optimizer="adamw8bit", embed_opt="adamw", lw=0)),
        ("Muon", dict(optimizer="muon", embed_opt="adamw", lw=0)),
        ("Muon-8bit(FP8)", dict(optimizer="muon8bit", embed_opt="adamw", lw=0)),
        ("APOLLO(r=64)", dict(optimizer="apollo", rank=64, embed_opt="adamw", lw=0)),
        ("LoRA(r=16,AllLin)", dict(peft="lora", lora_r=16, lw=0)),
        ("LoRA(r=256,AllLin)", dict(peft="lora", lora_r=256, lw=0)),
        ("SubPolar(r=64,Voc64,lw=1)", dict(optimizer="subpolar", rank=64, embed_opt="subpolar", vocab_rank=64, lw=1)),
        ("SubPolar(r=8,Voc16,lw=1)", dict(optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=1)),
    ]
    resolved = {
        name: (resolve_model_path(name, hf_id, fcfg, model_root), fcfg)
        for name, (hf_id, fcfg) in DEFAULT_MODELS.items()
    }
    active_names = selected_models if selected_models else list(DEFAULT_MODELS.keys())
    cells: list[dict] = []
    if mode in ("all", "matrix_a"):
        for mname in active_names:
            if mname not in resolved:
                raise ValueError(f"Unknown model {mname!r}; choose from {list(DEFAULT_MODELS.keys())}")
            mpath, fcfg = resolved[mname]
            for slen in (1024, 2048, 4096):
                for oname, okw in methods_main:
                    c = dict(
                        suite="matrix_a_bs1",
                        model_name=mname,
                        model_path=mpath,
                        from_config=fcfg,
                        seq_len=slen,
                        micro_bs=1,
                        ga=1,
                        chunked_ce=True,
                        method=oname,
                        warmup_steps=1 if mname == "Qwen3-14B-Base" else 2,
                        measure_steps=2 if mname == "Qwen3-14B-Base" else 3,
                    )
                    c.update(okw)
                    cells.append(c)

    if mode in ("all", "hook_throughput"):
        m4_path, _ = resolved["Qwen3-4B-Base"]
        m8_path, _ = resolved["Qwen3-8B-Base"]
        abls = [
            dict(suite="hook_abl", model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=1024, micro_bs=2, ga=16, chunked_ce=False, method="SubPolar(r=8,Voc16,ga16,lw=0,DenseCE)", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=0, warmup_steps=1, measure_steps=2),
            dict(suite="hook_abl", model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=1024, micro_bs=2, ga=16, chunked_ce=True, method="SubPolar(r=8,Voc16,ga16,lw=0,ChunkCE)", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=0, warmup_steps=1, measure_steps=2),
            dict(suite="hook_abl", model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=1024, micro_bs=2, ga=16, chunked_ce=True, method="SubPolar(r=8,Voc16,ga16,lw=2-async,ChunkCE)", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=2, warmup_steps=1, measure_steps=2),
            dict(suite="hook_abl", model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=1024, micro_bs=16, ga=2, chunked_ce=True, method="SubPolar(r=8,Voc16,bs16xga2,lw=1,ChunkCE)", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=1, warmup_steps=1, measure_steps=2),
            dict(suite="hook_abl", model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=1024, micro_bs=32, ga=1, chunked_ce=True, method="SubPolar(r=8,Voc16,bs32xga1,lw=1,ChunkCE)", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=1, warmup_steps=1, measure_steps=2),
            dict(suite="hard_cap_24gib", hard_cap_gib=24.0, model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=2048, micro_bs=2, ga=8, chunked_ce=True, method="SubPolar(r=8,Voc16,lw=2-async)@24GiB", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=2, warmup_steps=1, measure_steps=2),
            dict(suite="hard_cap_24gib", hard_cap_gib=24.0, model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=2048, micro_bs=4, ga=1, chunked_ce=True, method="SubPolar(r=8,Voc16,lw=1,bs4)@24GiB", optimizer="subpolar", rank=8, embed_opt="subpolar", vocab_rank=16, lw=1, warmup_steps=1, measure_steps=2),
            dict(suite="hard_cap_24gib", hard_cap_gib=24.0, model_name="Qwen3-4B-Base", model_path=m4_path, from_config=False, seq_len=2048, micro_bs=2, ga=8, chunked_ce=True, method="AdamW-8bit@24GiB", optimizer="adamw8bit", embed_opt="adamw", lw=0, warmup_steps=1, measure_steps=1),
            dict(suite="hard_cap_48gib", hard_cap_gib=48.0, model_name="Qwen3-8B-Base", model_path=m8_path, from_config=False, seq_len=2048, micro_bs=4, ga=1, chunked_ce=True, method="SubPolar(r=64,Voc64,lw=1,bs4)@48GiB", optimizer="subpolar", rank=64, embed_opt="subpolar", vocab_rank=64, lw=1, warmup_steps=1, measure_steps=2),
            dict(suite="hard_cap_48gib", hard_cap_gib=48.0, model_name="Qwen3-8B-Base", model_path=m8_path, from_config=False, seq_len=2048, micro_bs=4, ga=1, chunked_ce=True, method="AdamW-8bit@48GiB", optimizer="adamw8bit", embed_opt="adamw", lw=0, warmup_steps=1, measure_steps=1),
        ]
        cells.extend(abls)
    return cells


def main() -> None:
    ap = argparse.ArgumentParser(description="Isolated single-GPU peak VRAM & throughput systems matrix.")
    ap.add_argument("--gpu", type=int, required=True, help="CUDA GPU index.")
    ap.add_argument("--mode", default="all", choices=["all", "matrix_a", "hook_throughput"])
    ap.add_argument("--models", default=None, help="Comma-separated subset of model keys for matrix_a.")
    ap.add_argument("--model_root", default=os.environ.get("SUBPOLAR_MODEL_ROOT"), help="Optional local directory containing model folders.")
    ap.add_argument("--python", default=sys.executable, help="Python interpreter for isolated cell subprocesses.")
    ap.add_argument("--max_idle_mib", type=int, default=2000, help="Maximum pre-existing GPU memory (MiB) allowed.")
    ap.add_argument("--skip_idle_check", action="store_true", help="Skip nvidia-smi idle memory check.")
    ap.add_argument("--offline", action="store_true", help="Force HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE in workers.")
    ap.add_argument("--out_dir", default="runs/systems_matrix", help="Output directory for JSONL and CSV summaries.")
    args = ap.parse_args()

    if not args.skip_idle_check:
        check_idle_gpu(args.gpu, max_idle_mib=args.max_idle_mib)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"results_{args.mode}.jsonl"
    csv_path = out_dir / f"summary_{args.mode}.csv"

    done_keys: set[tuple[str, str, int, str]] = set()
    rows: list[dict] = []
    if jsonl_path.exists():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("status") in ("OK", "OOM"):
                    done_keys.add((r["suite"], r["model_name"], r["seq_len"], r["method"]))
                    rows.append(r)

    selected = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else None
    cells = build_cells(args.mode, selected, args.model_root)
    print(f"[systems_matrix] total cells={len(cells)}, already_done={len(done_keys)}, gpu={args.gpu}", flush=True)

    with open(jsonl_path, "a", encoding="utf-8") as jf:
        for idx, c in enumerate(cells, 1):
            key = (c["suite"], c["model_name"], c["seq_len"], c["method"])
            if key in done_keys:
                continue
            res = run_cell(args.gpu, c, python_exe=args.python, offline=args.offline)
            rec = {
                "suite": c["suite"],
                "model_name": c["model_name"],
                "seq_len": c["seq_len"],
                "micro_bs": c["micro_bs"],
                "ga": c["ga"],
                "method": c["method"],
                **res,
            }
            jf.write(json.dumps(rec) + "\n")
            jf.flush()
            rows.append(rec)
            print(
                f"[{idx}/{len(cells)}] {c['suite']} | {c['model_name']:14s} L={c['seq_len']:4d} | {c['method']:34s} -> "
                f"{rec['status']} peak={rec.get('peak_alloc_gb', 'N/A')}GB state={rec.get('total_state_gib', 'N/A')}GiB tok/s={rec.get('tok_s', 'N/A')}",
                flush=True,
            )

    fields = [
        "suite", "model_name", "seq_len", "micro_bs", "ga", "method", "status",
        "weight_gib", "state_2d_mib", "vocab_state_mib", "total_state_gib",
        "peak_alloc_gb", "peak_alloc_gib", "peak_reserved_gib", "step_s", "tok_s",
        "fits_24gb", "fits_48gb", "fits_80gb",
        "fits_24gib_res", "fits_48gib_res", "fits_80gib_res",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        w = csv.DictWriter(cf, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"[systems_matrix] COMPLETE -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
