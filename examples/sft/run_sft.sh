#!/usr/bin/env bash
# Qwen3 SFT orchestrator (SubPolar Track 2).
# Requires explicit GPUS env var (e.g. GPUS="0 1 2 3"); respects optional SUBPOLAR_EXCLUDED_GPUS.
# Arms file format per line: "name|train_args|eval_args(optional)"
set -uo pipefail

if [[ -z "${GPUS:-}" ]]; then
  echo "[run_sft] ERROR: Must set explicit GPUS env var (e.g. GPUS='0 1 2 3')" >&2
  exit 2
fi

HOST="$(hostname)"
GPU_LIST=(${GPUS//,/ })
for g in "${GPU_LIST[@]}"; do
  if ! [[ "${g}" =~ ^[0-7]$ ]]; then
    echo "[run_sft] ERROR: Invalid GPU index '${g}'" >&2
    exit 2
  fi
  if [[ -n "${SUBPOLAR_EXCLUDED_GPUS:-}" ]] && [[ ",${SUBPOLAR_EXCLUDED_GPUS// /,}," == *",${g},"* ]]; then
    echo "[run_sft] ERROR: GPU ${g} is excluded via SUBPOLAR_EXCLUDED_GPUS='${SUBPOLAR_EXCLUDED_GPUS}'." >&2
    exit 2
  fi
done

PYTHON="${PYTHON:-python3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
SFT_DIR="${REPO}/examples/sft"
OUT_ROOT="${OUT_ROOT:-${REPO}/runs/sft}"
ARMS="${1:?Usage: GPUS='0 1 2 3' bash run_sft.sh <arms_file>}"
MAXJOB="${MAXJOB:-${#GPU_LIST[@]}}"
MINFREE="${MINFREE:-105000}"
MAX_UTIL="${MAX_UTIL:-50}"
STRICT_IDLE="${STRICT_IDLE:-0}"
ACTIVE_JOBS="${SUBPOLAR_ACTIVE_JOBS:-}"
if [[ "${HF_OFFLINE:-0}" == "1" ]]; then
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export HF_DATASETS_OFFLINE=1
fi
export PYTHONPATH="${REPO}:${REPO}/examples/sft"

mkdir -p "${OUT_ROOT}"
if [[ -n "${ACTIVE_JOBS}" ]]; then
  mkdir -p "$(dirname "${ACTIVE_JOBS}")"
fi

mine_on() {
  local c=0 v
  for v in ${RUN_GPU[@]+"${RUN_GPU[@]}"}; do
    [[ "${v}" == "$1" ]] && c=$((c + 1))
  done
  echo "${c}"
}

pick_one() {
  local best="" bestscore=-1 g st used free util score mine
  for g in "${GPU_LIST[@]}"; do
    mine=$(mine_on "${g}")
    [[ "${mine}" -ge 1 ]] && continue
    st=$(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits -i "${g}")
    IFS=',' read -r used free util <<< "${st}"
    used="${used// /}"; free="${free// /}"; util="${util// /}"
    [[ "${STRICT_IDLE}" == "1" && "${used}" -gt 2000 ]] && continue
    [[ "${free}" -lt "${MINFREE}" ]] && continue
    [[ "${util}" -gt "${MAX_UTIL}" ]] && continue
    # Strongly prefer completely empty GPUs (used <= 2000 MiB), otherwise pick highest free memory
    score="${free}"
    [[ "${used}" -le 2000 ]] && score=$((free + 1000000))
    if [[ "${score}" -gt "${bestscore}" ]]; then
      best="${g}"
      bestscore="${score}"
    fi
  done
  echo "${best}"
}

run_arm() {
  local gpu="$1" name="$2" targs="$3" eargs="$4"
  local dir="${OUT_ROOT}/${name}"
  mkdir -p "${dir}"
  if [[ ! -f "${dir}/summary.json" ]]; then
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${SFT_DIR}/train_sft.py" \
      --out_dir "${OUT_ROOT}" --run_name "${name}" --save_ckpt 1 ${targs} > "${dir}/train.log" 2>&1 \
      || { echo "[${name}] TRAIN FAILED (see ${dir}/train.log)"; return 1; }
  fi
  if [[ ! -f "${dir}/gsm8k_full.json" ]]; then
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${SFT_DIR}/eval_gsm8k.py" \
      --model "${dir}/ckpt" --out "${dir}/gsm8k_full.json" ${eargs} > "${dir}/eval.log" 2>&1 \
      || { echo "[${name}] EVAL FAILED (see ${dir}/eval.log)"; return 1; }
    [[ "${KEEP_CKPT:-0}" == "1" ]] || rm -rf "${dir}/ckpt"
  fi
  echo "[$(date '+%T')] ${name} done: $("${PYTHON}" -c "import json;d=json.load(open('${dir}/gsm8k_full.json'))['summary'];m=d.get('mmlu_acc');print('EM %.4f genNLL %.4f'%(d['em'],d.get('gen_nll',float('nan')))+(' MMLU %.4f'%m if m is not None else ''))" 2>/dev/null)"
}

QUEUE=()
if [[ -f "${ARMS}" ]]; then
  while IFS= read -r line || [[ -n "${line}" ]]; do
    [[ -n "${line}" ]] && [[ "${line}" != \#* ]] && QUEUE+=("${line}")
  done < "${ARMS}"
fi
echo "[$(date '+%T')] arms: ${ARMS} (${#QUEUE[@]} arms) GPUS=(${GPU_LIST[*]}) MAXJOB=${MAXJOB} MINFREE=${MINFREE} OUT_ROOT=${OUT_ROOT}"

declare -A RUN_GPU=()
while [[ ${#QUEUE[@]} -gt 0 ]] || [[ ${#RUN_GPU[@]} -gt 0 ]]; do
  for name in ${RUN_GPU[@]+"${!RUN_GPU[@]}"}; do
    pgrep -f -- "--run_name ${name} " > /dev/null 2>&1 || pgrep -f -- "${OUT_ROOT}/${name}/ckpt" > /dev/null 2>&1 \
      || { echo "[$(date '+%T')] ${name} (GPU ${RUN_GPU[$name]}) finished"; unset "RUN_GPU[${name}]"; }
  done
  while [[ ${#QUEUE[@]} -gt 0 ]] && [[ ${#RUN_GPU[@]} -lt ${MAXJOB} ]]; do
    item="${QUEUE[0]}"
    if [[ ${#QUEUE[@]} -gt 1 ]]; then QUEUE=("${QUEUE[@]:1}"); else QUEUE=(); fi
    name="${item%%|*}"; rest="${item#*|}"; targs="${rest%%|*}"; eargs=""
    [[ "${rest}" == *"|"* ]] && eargs="${rest#*|}"
    [[ -z "${name}" ]] && continue
    [[ -f "${OUT_ROOT}/${name}/gsm8k_full.json" ]] && { echo "skip ${name}"; continue; }
    if pgrep -f -- "--run_name ${name} " > /dev/null 2>&1 || pgrep -f -- "${OUT_ROOT}/${name}/ckpt" > /dev/null 2>&1; then
      echo "skip ${name} (already running)"
      continue
    fi
    gpu=$(pick_one)
    if [[ -z "${gpu}" ]]; then
      if [[ ${#QUEUE[@]} -eq 0 ]]; then QUEUE=("${item}"); else QUEUE=("${item}" "${QUEUE[@]}"); fi
      echo "[$(date '+%T')] no allowed GPU with free>=${MINFREE}MB & util<=${MAX_UTIL}%; waiting"
      break
    fi
    # shellcheck disable=SC2086
    run_arm "${gpu}" "${name}" "${targs}" "${eargs}" &
    RUN_GPU[${name}]="${gpu}"
    if [[ -n "${ACTIVE_JOBS}" ]]; then
      echo "{\"pod\": \"${HOST}\", \"project\": \"subpolar\", \"gpu\": \"${gpu}\", \"pid\": $!, \"log_path\": \"${OUT_ROOT}/${name}/train.log\", \"desc\": \"subpolar sft: ${name}\", \"started_at\": \"$(date -u +%FT%TZ)\"}" >> "${ACTIVE_JOBS}"
    fi
    echo "[$(date '+%T')] launch ${name} on GPU ${gpu}"
    sleep 15
  done
  sleep 20
done
echo "[$(date '+%T')] all sft arms finished"
