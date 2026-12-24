# RLVR / Dr.GRPO Post-Training Harness

Standalone single-GPU Dr.GRPO and GRPO post-training harness (`train_grpo.py` and `eval_math.py`) targeting pure-base models such as `Qwen/Qwen3-4B-Base` and `Qwen/Qwen3-8B-Base` with full optimizer parity against `examples/sft/train_sft.py`:

- Supports `SubPolar` with opt-in `soft_spec_alpha`, unified `--embed_opt` modes (`adamw`, `freeze`, `subpolar`, `adafactor`, `adafactor_nolr`), `AdamW`, `AdamW-8bit`, `Muon`, `Muon-8bit`, `GaLore2`, `FIRA`, `APOLLO`, `APOLLO-Mini`, `SCALE`, and PEFT (`lora`, `dora`, `pissa`).
- Supports opt-in `--layerwise_step` modes `0`, `1`, and `2` via `LayerwiseStepController` to avoid holding full-model GPU gradient buffers during backward.
- Supports opt-in `--log_drift 1` for per-step update and cumulative drift spectral telemetry.
- Uses `--data_dir` or `SUBPOLAR_DATA_DIR` / `SUBPOLAR_MATH_DIR` for dataset discovery and `SUBPOLAR_EXCLUDED_GPUS` for optional multi-tenant GPU guarding in `run_grpo.sh`.
