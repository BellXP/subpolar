#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${1:-${REPO}/runs/benchmarks/throughput_e2e}"
DATA_BIN="${SUBPOLAR_FINEWEB_BIN:-${SUBPOLAR_DATA_DIR:-${REPO}/data/datasets}/fineweb_edu_qwen3/train_4b.bin}"
MODEL_CFG="${MODEL_CFG:-${REPO}/examples/pretrain/configs/qwen3_150m.json}"

if [[ -z "${GPU:-}" ]]; then
  echo "[throughput_bench] ERROR: Must specify explicit single GPU (e.g. GPU=0)" >&2
  exit 2
fi
if [[ "${GPU}" == *","* ]]; then
  echo "[throughput_bench] ERROR: Throughput benchmark must run sequentially on a single isolated GPU, got '${GPU}'" >&2
  exit 2
fi

if ! [[ "${GPU}" =~ ^[0-7]$ ]]; then
  echo "[throughput_bench] ERROR: Invalid single GPU index '${GPU}' (must be 0..7)" >&2
  exit 2
fi

HOST="$(hostname)"
if [[ -n "${SUBPOLAR_EXCLUDED_GPUS:-}" ]] && [[ ",${SUBPOLAR_EXCLUDED_GPUS// /,}," == *",${GPU},"* ]]; then
  echo "[throughput_bench] ERROR: GPU ${GPU} is excluded via SUBPOLAR_EXCLUDED_GPUS='${SUBPOLAR_EXCLUDED_GPUS}'." >&2
  exit 2
fi

PRE_SMI="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -i "${GPU}")"
MEM_USED="$(echo "${PRE_SMI}" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
UTIL_PCT="$(echo "${PRE_SMI}" | awk -F',' '{gsub(/ /,"",$3); print $3}')"
if [[ "${ALLOW_BUSY:-0}" != "1" ]] && { [[ "${MEM_USED}" -gt 50 ]] || [[ "${UTIL_PCT}" -gt 0 ]]; }; then
  echo "[throughput_bench] ERROR: GPU ${GPU} is not idle (${PRE_SMI})" >&2
  exit 2
fi

mkdir -p "${OUT_ROOT}"
export PYTHONPATH="${REPO}:${REPO}/examples/pretrain:${REPO}/third_party/poet"
if [[ "${HF_OFFLINE:-0}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
fi

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" - "${OUT_ROOT}" "${MODEL_CFG}" "${DATA_BIN}" "${GPU}" "${HOST}" <<'PY'
import datetime as dt
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig
from peft_pretraining.modeling_llama import LlamaForCausalLM
from subpolar.optim import BF16SRAdamW, SubPolar
from subpolar.baselines import ApolloAdamW, GaLoreAdamW, MuonOptimized
from poet_torch import POETConfig, POETModel, get_poet_optimizer
from poet_torch.utils.model_utils import get_poet_params

out_root = Path(sys.argv[1])
model_cfg_path = sys.argv[2]
data_bin_path = sys.argv[3]
phys_gpu = int(sys.argv[4])
host = sys.argv[5]


def smi_snap():
    s = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-i", str(phys_gpu)],
        text=True,
    ).strip()
    return s


batch_size = 64
grad_accum = 2
max_length = 512
tokens_per_step = batch_size * grad_accum * max_length

arr = np.memmap(data_bin_path, dtype=np.uint16, mode="r")
train_arr = arr[:-20_000_000]
max_start = len(train_arr) - max_length - 1
device = torch.device("cuda:0")

# Track-1 10-arm arena: GaLore timed=200 hits 1 SVD refresh (gap=200); POET-X timed=400 hits 1 merge (interval=400)
arms = [
    ("adamw_wd32sr", dict(opt="adamw_wd32sr", lr=3e-3, warmup=50, timed=200)),
    ("muon_wd32sr", dict(opt="muon_wd32sr", lr=3e-3, warmup=50, timed=200)),
    ("subpolar_r128", dict(opt="subpolar", rank=128, rule="fixed", lr=6e-3, warmup=50, timed=200)),
    ("subpolar_r256", dict(opt="subpolar", rank=256, rule="fixed", lr=6e-3, warmup=50, timed=200)),
    ("subpolar_parity", dict(opt="subpolar", rank=1000, rule="parity", lr=3e-3, warmup=50, timed=200)),
    ("apollo_r40", dict(opt="apollo", rank=40, lr=2e-2, warmup=50, timed=200)),
    ("apollo_r96", dict(opt="apollo", rank=96, lr=2e-2, warmup=50, timed=200)),
    ("apollo_r128", dict(opt="apollo", rank=128, lr=2e-2, warmup=50, timed=200)),
    ("galore_r128", dict(opt="galore", rank=128, lr=2e-2, warmup=50, timed=200)),
    ("poetx_b256", dict(opt="poet", block_size=256, merge_interval=400, lr=6e-3, poet_lr=3e-3, warmup=50, timed=400)),
]

pre_smi_all = smi_snap()
results = []
for name, cfg in arms:
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    torch.compiler.reset()
    torch.cuda.empty_cache()

    model_config = AutoConfig.from_pretrained(model_cfg_path)
    base_model = LlamaForCausalLM(model_config)
    poet_ref = None
    if cfg["opt"] == "poet":
        p_cfg = POETConfig(
            block_size=cfg["block_size"],
            merge_interval=cfg["merge_interval"],
            poet_lr=cfg["poet_lr"],
            base_lr=cfg["lr"],
            weight_decay=0.01,
        )
        model = POETModel(base_model, p_cfg).to(device=device, dtype=torch.bfloat16)
        poet_ref = model
        optimizer = get_poet_optimizer(model, p_cfg)
        poet_params = get_poet_params(model)
        hidden_2d = []
    else:
        model = base_model.to(device=device, dtype=torch.bfloat16)
        poet_params = []
        hidden_2d = [m.weight for n, m in model.named_modules() if isinstance(m, nn.Linear) and any(k in n for k in ("attn", "mlp"))]
        id_2d = {id(p) for p in hidden_2d}
        other = [p for p in model.parameters() if p.requires_grad and id(p) not in id_2d]
        if cfg["opt"] == "adamw_wd32sr":
            optimizer = BF16SRAdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.1, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337)
        elif cfg["opt"] == "muon_wd32sr":
            optimizer = MuonOptimized(lr=cfg["lr"], wd=0.1, muon_params=hidden_2d, adamw_params=other, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1337)
        elif cfg["opt"] == "subpolar":
            groups = [
                {"params": hidden_2d, "use_subpolar": True, "lr": cfg["lr"], "weight_decay": 0.1},
                {"params": other, "use_subpolar": False, "lr": cfg["lr"], "weight_decay": 0.1},
            ]
            optimizer = SubPolar(
                groups, lr=cfg["lr"], rank=cfg["rank"], rank_rule=cfg["rule"], beta1=0.9,
                scale_mode="spectral", weight_decay=0.1, seed=1337, track_stats=False,
                bf16_state=True, wd_in_fp32=True, stochastic_rounding=True,
            )
        elif cfg["opt"] == "apollo":
            groups = [
                {"params": other, "lr": cfg["lr"]},
                {"params": hidden_2d, "lr": cfg["lr"], "rank": cfg["rank"], "update_proj_gap": 200, "scale": 1.0, "scale_type": "channel", "proj": "random", "proj_type": "std"},
            ]
            optimizer = ApolloAdamW(groups, lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-6, weight_decay=0.1, seed=0)
        elif cfg["opt"] == "galore":
            groups = [
                {"params": other, "lr": cfg["lr"]},
                {"params": hidden_2d, "lr": cfg["lr"], "rank": cfg["rank"], "update_proj_gap": 200, "scale": 0.25, "proj_type": "std"},
            ]
            optimizer = GaLoreAdamW(groups, lr=cfg["lr"], betas=(0.9, 0.999), eps=1e-6, weight_decay=0.1)

    compiled = torch.compile(model)
    gen = torch.Generator(device="cpu").manual_seed(2337)
    torch.cuda.reset_peak_memory_stats(device)

    warmup_steps = cfg["warmup"]
    timed_steps = cfg["timed"]
    total_steps = warmup_steps + timed_steps
    # 3 equal-ish subwindows for variance estimate
    w1 = warmup_steps + timed_steps // 3
    w2 = warmup_steps + (2 * timed_steps) // 3
    sub_tps = []
    t_win = None
    steps_in_win = 0
    t_start = None

    for step in range(1, total_steps + 1):
        if step == warmup_steps + 1:
            torch.cuda.synchronize(device)
            t_start = time.perf_counter()
            t_win = t_start
            steps_in_win = 0
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            ix = torch.randint(0, max_start, (batch_size,), generator=gen).tolist()
            x = torch.from_numpy(np.stack([train_arr[i : i + max_length] for i in ix]).astype(np.int64)).to(device, non_blocking=True)
            loss = compiled(input_ids=x, attention_mask=torch.ones_like(x), labels=x).loss
            (loss / grad_accum).backward()
        optimizer.step()
        if poet_ref is not None:
            poet_ref.merge_if_needed(step)
        if step > warmup_steps:
            steps_in_win += 1
            if step in (w1, w2, total_steps):
                torch.cuda.synchronize(device)
                now = time.perf_counter()
                sub_tps.append((steps_in_win * tokens_per_step) / (now - t_win))
                t_win = now
                steps_in_win = 0

    elapsed = time.perf_counter() - t_start
    tok_per_sec = (timed_steps * tokens_per_step) / elapsed
    ms_per_step = (elapsed / timed_steps) * 1000.0
    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    if cfg["opt"] == "poet":
        s2d = sum(p.numel() * p.element_size() for p in poet_params) + sum(
            v.numel() * v.element_size() for p in poet_params for v in optimizer.state.get(p, {}).values() if isinstance(v, torch.Tensor)
        )
    elif hasattr(optimizer, "get_2d_state_bytes"):
        s2d = optimizer.get_2d_state_bytes()
    else:
        s2d = sum(v.numel() * v.element_size() for p in hidden_2d for v in optimizer.state.get(p, {}).values() if isinstance(v, torch.Tensor))

    rec = {
        "arm": name,
        "optimizer": cfg["opt"],
        "tok_per_sec_mean": round(tok_per_sec, 1),
        "tok_per_sec_std": round(statistics.stdev(sub_tps), 1) if len(sub_tps) > 1 else 0.0,
        "subwindow_tok_per_sec": [round(x, 1) for x in sub_tps],
        "ms_per_step": round(ms_per_step, 2),
        "state_2d_mb": round(s2d / (1024.0 * 1024.0), 4),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "warmup_steps": warmup_steps,
        "timed_steps": timed_steps,
    }
    results.append(rec)
    print(
        f"[bench] {name:16s} | {rec['tok_per_sec_mean']:10,.1f} +- {rec['tok_per_sec_std']:6,.1f} tok/s | "
        f"{ms_per_step:6.2f} ms/step | 2D state={rec['state_2d_mb']:7.3f} MB | peak VRAM={peak_vram_mb:8.1f} MB",
        flush=True,
    )
    del compiled, model, optimizer, poet_ref
    torch.cuda.empty_cache()

payload = {
    "env_meta": {
        "hostname": host,
        "gpu_index": phys_gpu,
        "gpu_name": torch.cuda.get_device_name(0),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pre_nvidia_smi": pre_smi_all,
        "post_nvidia_smi": smi_snap(),
        "tokens_per_step": tokens_per_step,
        "compiled": True,
    },
    "results": results,
}
(out_root / "throughput_summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
lines = [
    "| Arm | Optimizer | Tok/s Mean ± Std (Compiled, Idle GPU) | ms/step | 2D State (MB) | Peak VRAM (MB) |",
    "|---|---|---:|---:|---:|---:|",
]
for r in results:
    lines.append(
        f"| {r['arm']} | {r['optimizer']} | {r['tok_per_sec_mean']:,.1f} ± {r['tok_per_sec_std']:,.1f} | "
        f"{r['ms_per_step']:.2f} | {r['state_2d_mb']:.3f} | {r['peak_vram_mb']:.1f} |"
    )
md = "\n".join(lines) + "\n"
(out_root / "throughput_summary.md").write_text(md, encoding="utf-8")
print("\n" + md)
PY
