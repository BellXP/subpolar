# RLVR / Dr.GRPO Post-Training Harness

Standalone single-GPU Dr.GRPO and GRPO post-training harness (`train_grpo.py` and `eval_math.py`) targeting pure-base models such as `Qwen/Qwen3-4B-Base` and `Qwen/Qwen3-8B-Base` with full optimizer parity against `examples/sft/train_sft.py`:

- Supports `SubPolar` with opt-in `soft_spec_alpha`, `AdamW`, `AdamW-8bit`, `Muon`, `Muon-8bit`, `GaLore2`, `FIRA`, `APOLLO`, `APOLLO-Mini`, `SCALE`, and PEFT (`lora`, `dora`, `pissa`).
- Supports unified vocabulary optimization via `--embed_opt`: `subpolar` (factored subspace polar on embeddings/lm_head), `adamw` (standard AdamW), `adafactor` (factored row/column Adafactor with `--vocab_lr`), `adafactor_nolr` (scale-free Adafactor using internal relative step size), or `freeze`.
- Supports opt-in `--layerwise_step` modes `0` (standard), `1` (synchronous hook), and `2` (async pinned-CPU ring buffer) via `LayerwiseStepController`, plus `--log_drift 1` for per-step update and cumulative drift spectral telemetry.
- Uses `--data_dir` or `SUBPOLAR_DATA_DIR` / `SUBPOLAR_MATH_DIR` for dataset discovery and `SUBPOLAR_EXCLUDED_GPUS` for optional multi-tenant GPU guarding in `run_grpo.sh`.

## Minimal Runnable Example

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:examples/rl:examples/sft python examples/rl/train_grpo.py \
  --model Qwen/Qwen3-8B-Base --data_jsonl "${SUBPOLAR_DATA_DIR}/DAPO-Math-17k/unique_17k.jsonl" \
  --steps 300 --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --lr 3e-6 \
  --embed_opt subpolar --vocab_rank 64 --vocab_lr 1e-6 --layerwise_step 2 \
  --out_dir ./runs/rl --run_name qwen3_8b_r1zero_r64
```

See [docs/REPRODUCE.md](../../docs/REPRODUCE.md) section 5 for full dual-temperature (`T=0.6` and `T=1.0`) evaluation commands and `SFT -> RLVR` lifecycle runs.
