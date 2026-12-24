#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
MODEL="${MODEL:-Qwen/Qwen3-4B-Base}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_ROOT="${1:-${REPO}/runs/bench_layerwise_vram}"
SFT_PY="${REPO}/examples/sft/train_sft.py"
GRPO_PY="${REPO}/examples/rl/train_grpo.py"

if [[ -z "${GPU:-}" ]]; then
  echo "[bench_layerwise_vram] ERROR: Must specify explicit single GPU (e.g. GPU=0)" >&2
  exit 2
fi
if [[ "${GPU}" == *","* ]]; then
  echo "[bench_layerwise_vram] ERROR: Must run sequentially on a single GPU, got '${GPU}'" >&2
  exit 2
fi
if ! [[ "${GPU}" =~ ^[0-7]$ ]]; then
  echo "[bench_layerwise_vram] ERROR: Invalid single GPU index '${GPU}' (must be 0..7)" >&2
  exit 2
fi

if [[ -n "${SUBPOLAR_EXCLUDED_GPUS:-}" ]] && [[ ",${SUBPOLAR_EXCLUDED_GPUS// /,}," == *",${GPU},"* ]]; then
  echo "[bench_layerwise_vram] ERROR: GPU ${GPU} is excluded via SUBPOLAR_EXCLUDED_GPUS='${SUBPOLAR_EXCLUDED_GPUS}'." >&2
  exit 2
fi

PRE_SMI="$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits -i "${GPU}")"
MEM_USED="$(echo "${PRE_SMI}" | awk -F',' '{gsub(/ /,"",$2); print $2}')"
if [[ "${ALLOW_BUSY:-0}" != "1" ]] && [[ "${MEM_USED}" -gt 2000 ]]; then
  echo "[bench_layerwise_vram] ERROR: GPU ${GPU} is not idle (used ${MEM_USED} MiB > 2000 MiB: ${PRE_SMI})" >&2
  exit 2
fi

if [[ "${HF_OFFLINE:-0}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
fi
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${REPO}:${REPO}/examples/sft:${REPO}/examples/rl"

mkdir -p "${OUT_ROOT}"

run_sft_bench() {
  local name="$1"; shift
  local dir="${OUT_ROOT}/${name}"
  mkdir -p "${dir}"
  if [[ -f "${dir}/summary.json" ]]; then
    echo "[gpu${GPU}] skip ${name} (summary.json exists)"
    return 0
  fi
  echo "[$(date '+%T')] [gpu${GPU}] start SFT ${name}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${SFT_PY}" \
    --model "${MODEL}" \
    --out_dir "${OUT_ROOT}" --run_name "${name}" \
    --dataset nemotron_math --max_len 1024 --micro_bs 2 \
    --steps 10 --warmup 2 --seed 1337 --weight_decay 0.0 \
    --eval_every 999 --eval_math_batches 1 --eval_gen_batches 1 --save_ckpt 0 \
    "$@" > "${dir}/train.log" 2>&1
  echo "[$(date '+%T')] [gpu${GPU}] done SFT ${name}"
}

run_grpo_bench() {
  local name="$1"; shift
  local dir="${OUT_ROOT}/${name}"
  mkdir -p "${dir}"
  if [[ -f "${dir}/summary.json" ]]; then
    echo "[gpu${GPU}] skip ${name} (summary.json exists)"
    return 0
  fi
  echo "[$(date '+%T')] [gpu${GPU}] start GRPO ${name}"
  CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" "${GRPO_PY}" \
    --model "${MODEL}" \
    --out_dir "${OUT_ROOT}" --run_name "${name}" \
    --min_level 4 --max_level 5 --steps 60 --warmup 6 --stop_at_step 4 \
    --prompts_per_step 8 --group_size 8 --rollout_bs 64 --train_micro_bs 4 \
    --max_new_tokens 1280 --adv_norm dr_grpo --loss_norm dr_grpo \
    --clip_low 0.20 --clip_high 0.28 --kl_coef 0.0 --seed 1337 --weight_decay 0.0 \
    --save_ckpt 0 \
    "$@" > "${dir}/train.log" 2>&1
  echo "[$(date '+%T')] [gpu${GPU}] done GRPO ${name}"
}

# 9 SFT runs (10 steps each)
run_sft_bench sft_r8_spvoc8_ga1_lw0    --grad_accum 1  --layerwise_step 0 --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_r8_spvoc8_ga1_lw1    --grad_accum 1  --layerwise_step 1 --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_r8_spvoc8_ga16_lw0   --grad_accum 16 --layerwise_step 0 --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_r8_spvoc8_ga16_lw1   --grad_accum 16 --layerwise_step 1 --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_r8_spvoc8_ga16_lw2   --grad_accum 16 --layerwise_step 2 --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_r64_spvoc64_ga16_lw0 --grad_accum 16 --layerwise_step 0 --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 64 --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_r64_spvoc64_ga16_lw2 --grad_accum 16 --layerwise_step 2 --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 64 --vocab_lr 1e-5 --lr 5e-5 --aux_adamw_lr 1e-4
run_sft_bench sft_lora_r16_ga16_lw0    --grad_accum 16 --layerwise_step 0 --peft lora --lora_r 16 --lora_alpha 32 --lr 1e-4
run_sft_bench sft_adamw_ga16_lw0       --grad_accum 16 --layerwise_step 0 --optimizer adamw --lr 5e-6 --aux_adamw_lr 5e-6

# 6 GRPO runs (4 steps each, under 60-step LR schedule)
run_grpo_bench grpo_r8_spvoc8_lw0      --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 3e-5 --aux_adamw_lr 1e-5 --layerwise_step 0
run_grpo_bench grpo_r8_spvoc8_lw2      --optimizer subpolar --rank 8  --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 8  --vocab_lr 1e-5 --lr 3e-5 --aux_adamw_lr 1e-5 --layerwise_step 2
run_grpo_bench grpo_r64_spvoc64_lw0    --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 64 --vocab_lr 1e-5 --lr 3e-5 --aux_adamw_lr 1e-5 --layerwise_step 0
run_grpo_bench grpo_r64_spvoc64_lw2    --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --embed_opt subpolar --vocab_rank 64 --vocab_lr 1e-5 --lr 3e-5 --aux_adamw_lr 1e-5 --layerwise_step 2
run_grpo_bench grpo_lora_r16_lw0       --peft lora --lora_r 16 --lora_alpha 32 --lr 3e-4 --layerwise_step 0
run_grpo_bench grpo_adamw_lw0          --optimizer adamw --lr 2e-5 --aux_adamw_lr 2e-5 --layerwise_step 0

"${PYTHON}" - "${OUT_ROOT}" <<'PY'
import csv, json, os, sys
root = sys.argv[1]
names = [
    "sft_r8_spvoc8_ga1_lw0", "sft_r8_spvoc8_ga1_lw1",
    "sft_r8_spvoc8_ga16_lw0", "sft_r8_spvoc8_ga16_lw1", "sft_r8_spvoc8_ga16_lw2",
    "sft_r64_spvoc64_ga16_lw0", "sft_r64_spvoc64_ga16_lw2",
    "sft_lora_r16_ga16_lw0", "sft_adamw_ga16_lw0",
    "grpo_r8_spvoc8_lw0", "grpo_r8_spvoc8_lw2",
    "grpo_r64_spvoc64_lw0", "grpo_r64_spvoc64_lw2",
    "grpo_lora_r16_lw0", "grpo_adamw_lw0",
]
out_csv = os.path.join(root, "summary_bench_layerwise.csv")
with open(out_csv, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["run", "peak_gb", "wall_s", "total_state_bytes"])
    for n in names:
        with open(os.path.join(root, n, "summary.json")) as jf:
            s = json.load(jf)
        fin = s.get("final", s)
        row = [n, fin.get("peak_gb"), fin.get("wall_s"), fin.get("total_state_bytes")]
        w.writerow(row)
        print(f"{n:28s}  peak_gb={row[1]}  wall_s={row[2]}  state={row[3]}")
print(f"[bench_layerwise_vram] wrote {out_csv}")
PY
