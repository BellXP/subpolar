# SubPolar: Subspace Polar Optimization for Memory-Efficient Full-Parameter LLM Pretraining and Post-Training

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/BellXP/subpolar/releases/download/v1.0/SubPolar_preprint.pdf)
[![HF Collection](https://img.shields.io/badge/HF%20Collection-SubPolar-ffcc00.svg)](https://huggingface.co/collections/BellXP/subpolar-6b2bb6cbe50f7c173a4e6f15)
[![Pretrain Checkpoints](https://img.shields.io/badge/HF%20Models-Pretrain%2037-2b7a78.svg)](https://huggingface.co/BellXP/SubPolar-Pretrain-Checkpoints)
[![SFT Checkpoints](https://img.shields.io/badge/HF%20Models-SFT%2021-2b7a78.svg)](https://huggingface.co/BellXP/SubPolar-SFT-Checkpoints)
[![RLVR Checkpoints](https://img.shields.io/badge/HF%20Models-RLVR%2022-2b7a78.svg)](https://huggingface.co/BellXP/SubPolar-RLVR-Checkpoints)
[![Campaign Logs](https://img.shields.io/badge/HF%20Dataset-Campaign%20Logs-4c6ef5.svg)](https://huggingface.co/datasets/BellXP/SubPolar-Logs)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

> **SubPolar** is a full-parameter PyTorch optimizer that executes matrix polar orthogonalization inside a compact low-rank subspace with `O(r[m + n])` persistent state, zero `O(mn)` workspace buffers, and zero cuSOLVER calls, fitting 8B SFT under 24 GB and 8B online Dr.GRPO RLVR under 48 GB on one GPU with zero vLLM adapter rollout tax or BF16 merge drift.

![SubPolar Method and Single-GPU VRAM Ceilings](docs/assets/subpolar_overview.png)

## Release and Checkpoint Zoo

| Artifact | Location / Ref | Scope | Count / Size | License |
|---|---|---|---|---|
| **Code Release (`v1.0`)** | `main` / [`v1.0`](https://github.com/BellXP/subpolar/tree/v1.0) | Complete PyTorch & Triton optimizer, baselines, training/eval harnesses, probes, and docs | Full package + 60 tests | MIT |
| **Pretrain Checkpoints** | [BellXP/SubPolar-Pretrain-Checkpoints](https://huggingface.co/BellXP/SubPolar-Pretrain-Checkpoints) | FineWeb-Edu Qwen3-150M / 400M / 1.3B BF16 checkpoints | 37 checkpoints / 37.48 GB | Apache-2.0 |
| **SFT Checkpoints** | [BellXP/SubPolar-SFT-Checkpoints](https://huggingface.co/BellXP/SubPolar-SFT-Checkpoints) | OpenThoughts-114k & Tulu-3 BF16 checkpoints on Qwen3-4B / 8B & Llama-3.1-8B | 21 checkpoints / 268.28 GB | Apache-2.0 / Llama 3.1 |
| **RLVR Checkpoints** | [BellXP/SubPolar-RLVR-Checkpoints](https://huggingface.co/BellXP/SubPolar-RLVR-Checkpoints) | Dr.GRPO R1-Zero & SFT-to-RLVR lifecycle BF16 checkpoints on Qwen3-4B / 8B | 22 checkpoints / 218.92 GB | Apache-2.0 |
| **Campaign Telemetry Logs** | [BellXP/SubPolar-Logs](https://huggingface.co/datasets/BellXP/SubPolar-Logs) | Complete JSON / JSONL / CSV metrics, eval records, spectra, and training logs | 1,178 files / 123.46 MiB | MIT |

## Installation

```bash
git clone https://github.com/BellXP/subpolar.git
cd subpolar
pip install -e .
# Optional extras:
pip install -e ".[dev,sft]"
pip install -e ".[eval]"
```

## Quickstart

### 10-Line PyTorch Integration

```python
import torch
from torch import nn
from subpolar import LayerwiseStepController, build_subpolar_optimizer, summarize_state_bytes

model = nn.Sequential(nn.Linear(2048, 2048, bias=False), nn.Linear(2048, 2048, bias=False)).to(
    device="cuda", dtype=torch.bfloat16
)
opt = build_subpolar_optimizer(model, lr=5e-5, rank=64, soft_spec_alpha=0.15, embed_opt="subpolar", vocab_rank=16)
ctrl = LayerwiseStepController(opt, offload_grad_accum=False)
x = torch.randn(2, 16, 2048, device="cuda", dtype=torch.bfloat16)
with ctrl.step_on_backward(armed=True):
    model(x).square().mean().backward()
opt.step()
ctrl.remove()
print(summarize_state_bytes(opt, model))
```

### Loading Released Checkpoints with `transformers` and `vLLM`

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "BellXP/SubPolar-SFT-Checkpoints"
subfolder = "qwen3-8b/openthoughts-114k/subpolar/r64"

tok = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, subfolder=subfolder, torch_dtype=torch.bfloat16, device_map="auto"
)

# For vLLM (multi-checkpoint repositories have no root config.json):
local_root = snapshot_download(repo_id=repo_id, allow_patterns=f"{subfolder}/*")
vllm_model_path = f"{local_root}/{subfolder}"
# from vllm import LLM
# llm = LLM(model=vllm_model_path, dtype="bfloat16")
```

## Benchmark Summary

All numbers below match the companion paper and [BellXP/SubPolar-Logs](https://huggingface.co/datasets/BellXP/SubPolar-Logs) verbatim.

### Table 1: Single-GPU Hardware Ceilings and Online RL Serving Tax

| Optimizer | L3.1-8B Peak (GB) | Qwen3-8B Peak (GB) | Qwen3-8B tok/s | Qwen3-14B* Peak (GB) | Qwen3-14B* tok/s |
|---|---:|---:|---:|---:|---:|
| AdamW (FP32) | 102.74 | 105.83 | 1,614 | OOM | OOM |
| AdamW-8bit | 61.08 | 64.37 | 1,538 | 107.77 | 1,114 |
| Muon-8bit (FP8) | 53.89 | 57.21 | 1,286 | 94.15 | 700 |
| APOLLO r=64 | 48.06 | 51.45 | 1,135 | 82.70 | 764 |
| LoRA r=16 | 19.42 | 20.18 | 5,168 | 34.18 | 3,214 |
| LoRA r=256 | 28.49 | 29.22 | 3,434 | 48.14 | 2,190 |
| **SubPolar r=64, Voc64** | **20.90** | **21.96** | **3,090** | **36.73** | **2,282** |
| **SubPolar r=8, Voc16** | **20.58** | **21.63** | **3,508** | **36.25** | **2,491** |

- **Profiling protocol:** Sequence length `L=4096`, micro-batch 1, gradient checkpointing and chunked cross-entropy enabled, measured on 144 GB NVIDIA L20X GPUs. Qwen3-14B* denotes full 40-layer config-initialized profiling on one 144 GB GPU.

| Online RL Serving Path | 4B vLLM Adapter Tax (%) | 8B vLLM Adapter Tax (%) | p99 IS-Ratio Drift (%) | Max IS-Ratio Drift (%) |
|---|---:|---:|---:|---:|
| LoRA r=16 (Punica + BF16 merge) | 19.87 | 17.55 | 17.17 | 42.95 |
| LoRA r=64 (Punica + BF16 merge) | 19.52 | 17.07 | 16.18 | 63.40 |
| **SubPolar (Ours)** | **0.00** | **0.00** | **0.00** | **0.00** |

- **Measurement basis:** vLLM rollout throughput measured over 262,144 generated tokens; LoRA merge drift measured on real 15-step Dr.GRPO FP32-to-BF16 adapter merges recorded in `systems/probes/probes_summary.json`.

### Table 2: Cross-Scale FineWeb-Edu Pretraining

![Pretraining Dynamics and Gradient Effective Rank](docs/assets/subpolar_dynamics.png)

| Optimizer | 150M Val Loss | 150M ZS-6 (%) | 150M Hid / Tot (MiB) | 400M Val Loss | 400M ZS-6 (%) | 400M Hid / Tot (MiB) | 1.3B Val Loss | 1.3B ZS-6 (%) | 1.3B Hid / Tot (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Muon / Muon-8bit | **3.0458 ± 0.0007** | 47.72 ± 0.44 | 144.0 / 1,034.4 | 2.7340 | 53.34 | 258.8 / 1,446.3 | 2.4710 | 61.44 | 1,033.7 / 5,782.5 |
| AdamW-8bit (beta2=0.95) | 3.0928 ± 0.0012 | 47.40 ± 0.38 | 146.3 / 372.3 | 2.7617 | 52.66 | 524.1 / 825.6 | 2.4950 | 61.12 | 2,096.3 / 3,302.0 |
| AdamW FP32 (beta2=0.999) | 3.1093 ± 0.0023 | 46.96 ± 0.19 | 576.0 / 1,466.4 | 2.7629 | 52.63 | 2,064.0 / 3,251.4 | 2.4886 | 61.55 | 8,256.0 / 13,004.8 |
| **SubPolar r=d/2** | 3.0889 ± 0.0023 | 47.35 ± 0.35 | 113.4 / 114.1 | 2.7847 | 52.49 | 396.3 / 397.3 | 2.5086 | 60.51 | 1,584.6 / 1,586.6 |
| FIRA r=d/4 | 3.1853 ± 0.0022 | 46.48 ± 0.22 | 200.3 / 1,090.7 | 2.8699 | 51.02 | 720.0 / 1,907.4 | 2.6045 | 58.12 | 2,880.0 / 7,628.8 |
| **SubPolar r=d/4** | 3.2039 ± 0.0006 | 45.91 ± 0.39 | **59.7 / 60.4** | 2.8760 | 50.72 | **213.2 / 214.2** | 2.5933 | 57.38 | **852.3 / 854.3** |

- **Pretraining protocol:** Qwen3-150M trains 3.15B tokens (`n=3` mean ± sample SD), Qwen3-400M trains 8.39B tokens (`n=1`), and Qwen3-1.3B trains 20.97B tokens (`n=1`). Muon uses BF16 state at 150M and 8-bit state at 400M and 1.3B; AdamW-8bit hidden-2D state is de-conflated from vocabulary state.
- **Effective-rank regime:** Offline task-gradient probes on 4-step Qwen3-4B-Base show concentrated spectra (`18.67%` OpenThoughts SFT, `21.00%` DAPO RLVR), matching early 150M pretraining (`20.57%` at step 0, `22.32%` at step 500), whereas steady-state pretraining expands effective rank to `55.22%–62.64%`.

### Table 3: Post-Training SFT Across Three Base Models and Three Task Suites

| Method | Qwen3-8B State (GiB) | Qwen3-8B Peak (GB) | L3.1-8B Tulu-3 Gen-3 | Qwen3-4B Tulu-3 Gen-3 | Qwen3-8B Tulu-3 Gen-3 | Qwen3-4B OT Math-5 | Qwen3-8B OT Math-5 | Qwen3-4B CS-170k |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base Checkpoint (Step 0) | 0.00 | 16.39 | 41.72 | 61.72 | 68.09 | 30.77 | 37.75 | 65.44 |
| AdamW (FP32) | 61.03 | 105.83 | 46.25 ± 0.66 | 60.76 ± 0.40 | 64.00 ± 0.45 | 27.70 | 36.60 | **69.07 ± 0.22** |
| Muon (BF16) | 22.21 | 64.15 | 42.14 | 59.50 ± 0.96 | 61.36 | 31.21 ± 0.87 | 23.17 | 64.68 |
| APOLLO r=64 | 10.38 | 51.45 | 47.92 | 59.84 | 62.14 | 31.79 | 42.37 | 65.78 |
| LoRA r=64 | 1.30 | 25.05 | 49.81 | 60.73 ± 0.44 | 62.96 | 32.17 ± 0.51 | 26.41 | 67.10 |
| **SubPolar r=8** | **0.052** | **23.14** | 47.61 ± 0.52 | 60.42 ± 0.28 | 62.94 ± 0.78 | 29.63 | 42.33 | 66.32 ± 0.50 |
| **SubPolar r=64** | 0.365 | **23.48** | 46.07 | 59.68 | 64.46 | 31.31 ± 4.20 | 41.59 | 65.57 |

- **SFT protocol:** 1,000 steps on Tulu-3 and OpenThoughts-114k; 1,300 steps on Commonsense-170k. Values with `±` denote `n=3` mean ± sample SD; single values denote seed 1337. Qwen3-8B SubPolar r=8 peaks at 23.14 GB under canonical micro-batch 4 and 26.22 GB under micro-batch 8.

### Table 4: Online Dr.GRPO RLVR and Multi-Stage SFT-to-RLVR Lifecycle

| Regime and Optimizer | Seeds (0.6, 1.0) | State (MiB) | Peak (GB) | Math-5 T=0.6 (%) | Math-5 T=1.0 (%) | H_term | Skips |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-4B R1-Zero, AdamW 1e-6 | 3, 3 | 30,689.0 | 75.30 | 36.40 ± 0.37 | 16.55 ± 6.65 | 0.259 | 1.0 |
| Qwen3-4B R1-Zero, Muon 3e-6 | 1, 1 | 9,899.0 | 53.50 | 38.48 | 13.42 | 7.212 | 10.0 |
| Qwen3-4B R1-Zero, Muon 1e-6 | 1, 1 | 9,899.0 | 53.50 | 37.82 | 22.86 | 0.172 | 0.0 |
| Qwen3-4B R1-Zero, LoRA r=64 1e-5 | 3, 3 | 1,008.0 | 37.18 | 36.04 ± 0.65 | 17.25 ± 3.32 | 0.264 | 1.7 |
| **Qwen3-4B R1-Zero, SubPolar r=8 3e-6** | 3, 2 | **37.7** | **35.24** | 36.47 ± 0.35 | 7.79 ± 0.52 | 0.702 | 1.0 |
| Qwen3-8B R1-Zero, AdamW-8bit 1e-6 | 1, 1 | 22,953.4 | 83.86 | 38.98 | 7.37 | 4.823 | 15.0 |
| Qwen3-8B R1-Zero, Muon 3e-6 | 1, 1 | 22,746.4 | 83.64 | 38.98 | 10.14 | 3.270 | 132.0 |
| Qwen3-8B R1-Zero, LoRA r=64 1e-5 | 1, 1 | 1,332.0 | 46.20 | 40.40 | 19.11 | 0.292 | 1.0 |
| **Qwen3-8B R1-Zero, SubPolar r=8 3e-6** | 1, 1 | **53.5** | **43.60** | 40.03 | 10.23 | 0.864 | 0.0 |
| **Qwen3-8B R1-Zero, SubPolar r=64 3e-6** | 1, 1 | 373.5 | **43.93** | 40.78 | 18.13 | 0.223 | 0.0 |
| Qwen3-4B SFT to RLVR, AdamW 1e-6 | 1, 1 | 30,689.0 | 75.30 | 31.69 | 28.71 | 0.095 | 0.0 |
| Qwen3-4B SFT to RLVR, LoRA r=64 1e-5 | 1, 1 | 1,008.0 | 37.18 | 31.82 | 29.08 | 0.232 | 1.0 |
| Qwen3-4B SFT to RLVR, SubPolar r=64 to r=64 3e-6 | 1, 1 | 272.4 | 35.49 | 32.71 | 9.93 | 3.051 | 3.0 |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=8 1e-6** | 1, 1 | **37.7** | **35.24** | 34.02 | 29.42 | 0.233 | 1.0 |

- **RLVR protocol:** 300 steps of online Dr.GRPO on DAPO-Math-17k with Step-0 baselines of 30.77% on Qwen3-4B and 37.75% on Qwen3-8B at T=0.6. SubPolar is the only evaluated full-parameter optimizer fitting 8B online RLVR under 48 GB on a single GPU. Across the 26 T=1.0-evaluated runs, terminal entropy `H_term` strongly anti-correlates with T=1.0 Math-5 accuracy with Spearman rho = -0.8248 and p = 2.20e-7.

## Repository Layout

- `subpolar/optim/`: Core `SubPolar` optimizer, fused Triton stochastic-rounding writeback, `MultiOpt` factory, and `LayerwiseStepController`.
- `subpolar/baselines/`: Matched-protocol implementations of `AdamW-8bit`, `Muon`, `Muon-8bit`, `GaLore2`, `FIRA`, `APOLLO`, `APOLLO-Mini`, and `SCALE`.
- `examples/pretrain/`: FineWeb-Edu Qwen3-150M / 400M / 1.3B pretraining harness and configs.
- `examples/sft/`: Pure-base SFT harness for Tulu-3, OpenThoughts-114k, Commonsense-170k, and GSM8K evaluation.
- `examples/rl/`: Standalone single-GPU Dr.GRPO / GRPO RLVR harness and math grader.
- `eval/`: Uniform vLLM + lm-eval benchmark suite (`eval_community_suite.py`).
- `benchmarks/`: Hardware VRAM ceiling matrix, vLLM rollout tax, and offline gradient-spectrum probes.
- `scripts/`: Dataset preparation utilities and `update_arxiv_links.py`.
- `docs/`: [DESIGN.md](docs/DESIGN.md), [REPRODUCE.md](docs/REPRODUCE.md), and bundled figures and preprint PDF in `docs/assets/`.
- `tests/`: 60 CPU/GPU unit and harness tests (`pytest -v`).

## Running Unit Tests

```bash
CUDA_VISIBLE_DEVICES=0 pytest -v
```

## License

Code is released under the [MIT License](LICENSE). Model checkpoints follow their respective base-model licenses (`Apache-2.0` for Qwen3-based checkpoints and the Meta Llama 3.1 Community License Agreement for Llama-3.1-8B-derived SFT checkpoints).

## Citation

```bibtex
@article{xu2026subpolar,
  title={SubPolar: Subspace Polar Optimization for Memory-Efficient Full-Parameter LLM Pretraining and Post-Training},
  author={Xu, Peng and Sun, Jiacheng},
  journal={Preprint},
  year={2026},
  url={https://github.com/BellXP/subpolar}
}
```
