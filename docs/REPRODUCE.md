# Reproducing SubPolar Experiments

All commands run from the repository root. Set `SUBPOLAR_DATA_DIR` to your local datasets root if different from `data/datasets`, and optionally set `SUBPOLAR_EXCLUDED_GPUS="0,1"` to block specific GPU indices on shared hosts.

## 1. Environment and Data Preparation

```bash
pip install -e ".[dev,sft,eval]"
export SUBPOLAR_DATA_DIR="./data/datasets"
export SUBPOLAR_MATH_DIR="${SUBPOLAR_DATA_DIR}/hendrycks_math"

# Tokenize FineWeb-Edu with the Qwen3 tokenizer (outputs train_4b.bin, train_22b.bin, and val.bin)
python scripts/data/tokenize_fineweb_qwen3.py --out_dir "${SUBPOLAR_DATA_DIR}/fineweb_edu_qwen3"

# Download and standardize community SFT/RLVR datasets
python scripts/data/prepare_community_datasets.py --data_dir "${SUBPOLAR_DATA_DIR}" --download_hf
python scripts/data/format_sft_community_jsonl.py --data_dir "${SUBPOLAR_DATA_DIR}"
```

## 2. Practical Footprint, On-Policy Rollout Fidelity, and Spectral Probes

```bash
# 5-model single-GPU VRAM and throughput matrix
CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_systems_matrix.py \
  --gpu 0 --out_dir ./runs/systems

# vLLM Punica adapter rollout overhead benchmark (Qwen3-4B-Base / Qwen3-8B-Base)
CUDA_VISIBLE_DEVICES=0 python benchmarks/bench_vllm_rollout_tax.py \
  --model Qwen/Qwen3-4B-Base --out ./runs/systems/vllm_rollout_tax_4b.json

# Offline exact FP32 gradient spectra, counterfactual L=2048 VRAM, and real 15-step LoRA merge drift
CUDA_VISIBLE_DEVICES=0 python benchmarks/probes/run_spectrum_drift_probes.py \
  --gpu 0 --out ./runs/systems/probes/probes_summary.json

# Steady-state pretraining checkpoint gradient spectrum
CUDA_VISIBLE_DEVICES=0 python benchmarks/probes/probe_ckpt_spectrum.py \
  --ckpt qwen3_150m_subpolar@6000=./runs/pretrain/qwen3_150m_subpolar/ckpt \
  --data_bin "${SUBPOLAR_DATA_DIR}/fineweb_edu_qwen3/train_4b.bin" \
  --out ./runs/systems/probes/steady_150m.json

# Trajectory singular-spectrum probe (pure CPU, W_T - alpha_T * W_0)
CUDA_VISIBLE_DEVICES="" python benchmarks/probes/probe_trajectory_rank.py \
  --base_dir ./models/Qwen3-8B-Base \
  --ckpt subpolar_r8=./runs/sft/qwen3_8b_ot_r8/ckpt \
  --ckpt lora_r64=./runs/sft/qwen3_8b_ot_lora64/ckpt \
  --layers 0,18,35 --alpha_T 1.0 --bi_ulp --threads 8 \
  --out ./runs/systems/probes/trajectory_spectra_8b.json

# Bi-ULP tail-calibrated Spiked-MP denoising (pure CPU, 1.15x signal-mode threshold)
CUDA_VISIBLE_DEVICES="" python benchmarks/probes/denoise_spiked_mp.py \
  --base_dir ./models/Qwen3-8B-Base \
  --ckpt lora_r64=./runs/sft/qwen3_8b_ot_lora64/ckpt \
  --ckpt subpolar_r8=./runs/sft/qwen3_8b_ot_r8/ckpt \
  --layers 0,18,35 --tail_frac 0.75 --threads 8 \
  --out ./runs/systems/probes/spiked_mp_denoised_8b.json

# End-of-post-training exact FP32 task-gradient spectrum probe (read-only)
CUDA_VISIBLE_DEVICES=0 python benchmarks/probes/probe_posttrain_end_spectra.py \
  --data_dir "${SUBPOLAR_DATA_DIR}" \
  --dapo_jsonl "${SUBPOLAR_DATA_DIR}/DAPO-Math-17k/unique_17k.jsonl" \
  --sft_ckpt subpolar_r64@1000=./runs/sft/qwen3_4b_ot_r64/ckpt \
  --rlvr_ckpt subpolar_r8@300=./runs/rl/qwen3_4b_r1zero_r8/ckpt \
  --out ./runs/systems/probes/posttrain_end_spectra.json
```

## 3. FineWeb-Edu Pretraining

```bash
# Qwen3-150M (3.15B tokens, 6,000 steps, global batch 512, L=1024)
PYTHONPATH=.:examples/pretrain torchrun --standalone --nproc_per_node=1 \
  examples/pretrain/torchrun_main.py \
  --single_gpu --use_hf_model \
  --model_config examples/pretrain/configs/qwen3_150m.json \
  --batch_size 64 --total_batch_size 512 --max_length 1024 \
  --num_training_steps 6000 --warmup_steps 600 --scheduler cosine --min_lr_ratio 0.1 \
  --optimizer subpolar --subpolar_rank 384 --subpolar_rank_rule fixed \
  --embed_opt adafactor_nolr --vocab_lr 3e-3 --non2d_lr 3e-3 --bf16_wd32_sr \
  --pretokenized_bin "${SUBPOLAR_DATA_DIR}/fineweb_edu_qwen3/train_4b.bin" \
  --pretokenized_val_bin "${SUBPOLAR_DATA_DIR}/fineweb_edu_qwen3/val.bin" --bin_dtype uint32 \
  --lr 6e-3 --weight_decay 0.1 --grad_clipping 1.0 --dtype bfloat16 --seed 1337
```

Use `train_22b.bin` with `examples/pretrain/configs/qwen3_400m.json` (`--num_training_steps 16000 --subpolar_rank 512 --lr 2e-3`) for Qwen3-400M and `examples/pretrain/configs/qwen3_1p3b.json` (`--num_training_steps 40000 --subpolar_rank 1024 --lr 1.5e-3`) for Qwen3-1.3B.

### Opt-In Subspace Tracking and Transport Ablations (`2x2` Matrix)

- Continuous tracking with transport (default): `--subpolar_update_gap 1 --subpolar_transport 1`
- Continuous tracking without transport: `--subpolar_update_gap 1 --subpolar_transport 0`
- Periodic 200-step refresh with transport: `--subpolar_update_gap 200 --subpolar_transport 1`
- Periodic 200-step refresh without transport: `--subpolar_update_gap 200 --subpolar_transport 0`
- Disable 1-step Newton-Schulz basis realignment: `--subpolar_ns1_realign 0`
- Enable soft spectral damping inside the subspace: `--subpolar_soft_spec_alpha 0.15`

## 4. Pure-Base Supervised Fine-Tuning

```bash
# OpenThoughts-114k Long-CoT SFT (Qwen3-8B-Base, SubPolar r=64, Voc64, async layerwise stepping)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:examples/sft python examples/sft/train_sft.py \
  --model Qwen/Qwen3-8B-Base --dataset openthoughts --data_dir "${SUBPOLAR_DATA_DIR}" \
  --n_train 64000 --steps 1000 --warmup 100 --micro_bs 4 --grad_accum 16 --max_len 2048 \
  --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --lr 5e-5 --aux_adamw_lr 5e-5 \
  --embed_opt subpolar --vocab_rank 64 --vocab_lr 2e-5 --layerwise_step 2 \
  --seed 1337 --save_ckpt 1 --out_dir ./runs/sft --run_name qwen3_8b_ot_r64

# Uniform suite evaluation (choose: sft_general | rlvr_math5 | commonsense8)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python eval/eval_community_suite.py \
  --model ./runs/sft/qwen3_8b_ot_r64/ckpt --suite rlvr_math5 \
  --temperature 0.6 --top_p 0.95 --max_tokens 3072 \
  --out ./runs/sft/qwen3_8b_ot_r64/eval_rlvr_math5.json
```

Pass `--dataset tulu3` for Tulu-3 General-3 or `--dataset commonsense170k --steps 1300` for Commonsense-8. Add `--sft_rms_match 1` to reproduce the entrywise RMS-matching ablation.

## 5. Online Dr.GRPO RLVR and SFT-to-RLVR Lifecycle

```bash
# Qwen3-8B-Base R1-Zero Dr.GRPO (300 steps on DAPO-Math-17k)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:examples/rl:examples/sft python examples/rl/train_grpo.py \
  --model Qwen/Qwen3-8B-Base --data_dir "${SUBPOLAR_DATA_DIR}" \
  --data_jsonl "${SUBPOLAR_DATA_DIR}/DAPO-Math-17k/unique_17k.jsonl" \
  --steps 300 --warmup 30 --prompts_per_step 8 --group_size 8 --rollout_bs 64 --train_micro_bs 2 \
  --max_new_tokens 2048 \
  --adv_norm dr_grpo --loss_norm dr_grpo --clip_low 0.20 --clip_high 0.28 --kl_coef 0.0 \
  --optimizer subpolar --rank 64 --soft_spec_alpha 0.15 --lr 3e-6 --aux_adamw_lr 1e-6 \
  --embed_opt subpolar --vocab_rank 64 --vocab_lr 1e-6 --layerwise_step 2 \
  --seed 1337 --save_ckpt 1 --out_dir ./runs/rl --run_name qwen3_8b_r1zero_r64

# Dual-temperature Math-5 evaluation (T=0.6 and T=1.0)
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python eval/eval_community_suite.py \
  --model ./runs/rl/qwen3_8b_r1zero_r64/ckpt --suite rlvr_math5 \
  --temperature 0.6 --top_p 0.95 --out ./runs/rl/qwen3_8b_r1zero_r64/eval_math5_t06.json
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python eval/eval_community_suite.py \
  --model ./runs/rl/qwen3_8b_r1zero_r64/ckpt --suite rlvr_math5 \
  --temperature 1.0 --top_p 1.0 --out ./runs/rl/qwen3_8b_r1zero_r64/eval_math5_t10.json
```

For multi-stage `SFT -> RLVR` lifecycle runs, pass the saved OpenThoughts-114k SFT checkpoint path to `--model` with `--rank 8 --vocab_rank 16 --lr 1e-6`.

## 6. Updating arXiv Links After Preprint Posting

```bash
python scripts/update_arxiv_links.py --arxiv-id 2701.12345 --repo-dir . --dry-run
python scripts/update_arxiv_links.py --arxiv-id 2701.12345 --repo-dir .
```
