#!/usr/bin/env bash
# Qwen3 standalone single-GPU GRPO / Dr.GRPO orchestrator (SubPolar Stage C).
# Requires explicit GPUS env var (e.g. GPUS="0 1 2 3"); respects optional SUBPOLAR_EXCLUDED_GPUS.
# Arms file format per line: "name|train_args|eval_args(optional)"
set -uo pipefail

if [[ -z "${GPUS:-}" ]]; then
  echo "[run_grpo] ERROR: Must set explicit GPUS env var (e.g. GPUS='0 1 2 3')" >&2
  exit 2
fi

HOST="$(hostname)"
GPU_LIST=(${GPUS//,/ })
for g in "${GPU_LIST[@]}"; do
  if ! [[ "${g}" =~ ^[0-7]$ ]]; then
    echo "[run_grpo] ERROR: Invalid GPU index '${g}'" >&2
    exit 2
  fi
  if [[ -n "${SUBPOLAR_EXCLUDED_GPUS:-}" ]] && [[ ",${SUBPOLAR_EXCLUDED_GPUS// /,}," == *",${g},"* ]]; then
    echo "[run_grpo] ERROR: GPU ${g} is excluded via SUBPOLAR_EXCLUDED_GPUS='${SUBPOLAR_EXCLUDED_GPUS}'." >&2
    exit 2
  fi
done

PYTHON="${PYTHON:-python3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RL_DIR="${REPO}/examples/rl"
SFT_DIR="${REPO}/examples/sft"
OUT_ROOT="${OUT_ROOT:-${REPO}/runs/rl}"
ARMS="${1:?Usage: GPUS='0 1 2 3' bash run_grpo.sh <arms_file>}"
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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONPATH="${REPO}:${RL_DIR}:${SFT_DIR}"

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
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${RL_DIR}/train_grpo.py" \
      --out_dir "${OUT_ROOT}" --run_name "${name}" --save_ckpt 1 ${targs} > "${dir}/train.log" 2>&1 \
      || { echo "[${name}] TRAIN FAILED (see ${dir}/train.log)"; return 1; }
  fi
  if [[ ! -f "${dir}/math_eval.json" ]]; then
    # shellcheck disable=SC2086
    CUDA_VISIBLE_DEVICES="${gpu}" "${PYTHON}" "${RL_DIR}/eval_math.py" \
      --model "${dir}/ckpt" --out "${dir}/math_eval.json" ${eargs} > "${dir}/eval.log" 2>&1 \
      || { echo "[${name}] EVAL FAILED (see ${dir}/eval.log)"; return 1; }
    [[ "${KEEP_CKPT:-0}" == "1" ]] || rm -rf "${dir}/ckpt"
  fi
  echo "[$(date '+%T')] ${name} done: $("${PYTHON}" -c "import json;d=json.load(open('${dir}/math_eval.json'))['summary'];g=d.get('gsm8k_em');m=d.get('mmlu_acc');print('MATH500 %.4f'%d['math_em']+(' GSM8K %.4f'%g if g is not None else '')+(' MMLU %.4f'%m if m is not None else ''))" 2>/dev/null)"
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
    [[ -f "${OUT_ROOT}/${name}/math_eval.json" ]] && { echo "skip ${name}"; continue; }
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
      echo "{\"pod\": \"${HOST}\", \"project\": \"subpolar\", \"gpu\": \"${gpu}\", \"pid\": $!, \"log_path\": \"${OUT_ROOT}/${name}/train.log\", \"desc\": \"subpolar grpo: ${name}\", \"started_at\": \"$(date -u +%FT%TZ)\"}" >> "${ACTIVE_JOBS}"
    fi
    echo "[$(date '+%T')] launch ${name} on GPU ${gpu}"
    sleep 15
  done
  sleep 20
done
echo "[$(date '+%T')] all grpo arms finished"
