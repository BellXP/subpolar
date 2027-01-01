# SubPolar: Moving-Subspace Polar Optimization Across Language Model Training

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/BellXP/subpolar/releases/download/v1.0/SubPolar_preprint.pdf)
[![HF Collection](https://img.shields.io/badge/HF%20Collection-SubPolar-ffcc00.svg)](https://huggingface.co/collections/BellXP/subpolar-6b2bb6cbe50f7c173a4e6f15)
[![SFT Checkpoints](https://img.shields.io/badge/HF%20Models-SFT%2021-2b7a78.svg)](https://huggingface.co/BellXP/SubPolar-SFT-Checkpoints)
[![RLVR Checkpoints](https://img.shields.io/badge/HF%20Models-RLVR%2031-2b7a78.svg)](https://huggingface.co/BellXP/SubPolar-RLVR-Checkpoints)
[![Pretrain Checkpoints](https://img.shields.io/badge/HF%20Models-Pretrain%2039-2b7a78.svg)](https://huggingface.co/BellXP/SubPolar-Pretrain-Checkpoints)
[![Campaign Logs](https://img.shields.io/badge/HF%20Dataset-Campaign%20Logs-4c6ef5.svg)](https://huggingface.co/datasets/BellXP/SubPolar-Logs)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)

> **SubPolar** delivers full-parameter LLM post-training—SFT, online RLVR, and multi-stage `Math → Code` cascaded RL—on **unmodified BF16 weights** in **`53.5 MiB` optimizer state (`1,168×` smaller than AdamW)**, curbing catastrophic forgetting, escaping LoRA's static rank ceiling, and serving in **vLLM with `0.0%` adapter overhead**.

<p align="center">
  <a href="#at-a-glance-qwen3-8b-post-training">At a Glance</a> ·
  <a href="#when-to-use-subpolar">When to Use</a> ·
  <a href="#quickstart-sft--rlvr--vllm">Quickstart</a> ·
  <a href="#headline-results">Results</a> ·
  <a href="#release-and-checkpoint-zoo">Checkpoints</a> ·
  <a href="#citation">Citation</a>
</p>

---

## At a Glance (`Qwen3-8B` Post-Training)

| Optimizer (`Qwen3-8B`) | SFT Math-5 (%) | SFT General-3 (%) | Cascade Code-4 `pass@4` (%) | Cascade Math-5 `T=0.6` (%) | Opt State (MiB) | SFT Peak (GB) | vLLM Overhead (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SubPolar (`r=8` / `r=64`)** | **42.33** | **69.68** | **86.80** | **41.66** | **53.5** | **23.2** | **0.0** |
| AdamW / AdamW-8bit | 36.60 | 64.84 | 85.77 | 41.36 | 22,953.4 | 105.8 | 0.0 |
| Muon (BF16) | 23.17 | 65.02 | 85.80 | 41.53 | 22,746.4 | 64.2 | 0.0 |
| LoRA (`r=64`) | 26.41 | 57.24 | 85.17 | 41.26 | 1,332.0 | 25.1 | 17.1 |

- Bold marks the best value in each column (highest accuracy, smallest state/VRAM, or lowest serving overhead). SFT columns show seed-1337 `OpenThoughts-114k` (`SubPolar r=8` achieves `42.33%` Math-5 / `23.2 GB` peak / `53.5 MiB` state; `SubPolar r=64` achieves `69.68%` General-3 with `50.46%` IFEval vs. `68.09%` Base). Cascade columns show post-`v1.0` shared-start `Math-RLVR → Code-RLVR` (`SubPolar r=8` vs. `AdamW-8bit`, `Muon`, and `LoRA r=64`, starting from `85.06%` Code-4 `pass@4` / `40.71%` Math-5).

## When to Use SubPolar

| Training Regime | Gradient Spectral Dispersion | Recommendation & Expected Outcome |
|---|---|---|
| **Post-Training SFT & Online / Cascaded RLVR** *(Sweet Spot)* | Concentrated (< 36% effective rank) | **Use SubPolar r=8 to r=64.** Cuts optimizer state 167×–1,168×, fits 8B SFT in 23.2 GB and 8B RLVR in 43.6 GB, prevents catastrophic forgetting, beats LoRA on Math → Code cascade (+2.13 pp avg@4), and eliminates vLLM adapter merge drift. |
| **Memory-Constrained Pretraining** | Dispersed (55%–63% effective rank) | **Use SubPolar r=d/2 with FactoredAdafactor vocab.** Beats same-budget subspace baselines (FIRA / GaLore 2 / APOLLO) by 0.085–0.096 nats at 1.8× smaller hidden state and approaches AdamW at 4×–12× smaller total state. |
| **Compute-Rich Pretraining** *(Honest Boundary)* | Dispersed (55%–63% effective rank) | **Use full-rank Muon.** High pretraining spectral dispersion creates a per-step capture-bandwidth ceiling where Muon stays ~0.04 nats ahead at 3.6×–9.1× larger total state. |

## Why SubPolar

1. **Zero-Forgetting SFT & Positive Cross-Domain RL Cascade:** On `Qwen3-8B` `OpenThoughts-114k` SFT, `SubPolar r=64` beats `AdamW` (`+4.99 pp`), `LoRA r=64` (`+15.18 pp`), and `Muon` (`+18.42 pp`) on target `Math-5` while keeping `General-3` at **`69.68%`** (`50.46%` IFEval vs. `37.89%` AdamW / `19.22%` LoRA). In shared-start 8B `Math → Code` RLVR, `SubPolar r=8` achieves `#1` `Code-4 pass@4` (`86.80%`, leading or tying all four code benchmarks) and boosts `Math-5` (`40.71% → 41.66%`) while `LoRA r=64` stalls (`-0.04 pp` `avg@4`).
2. **Moving-Subspace Decoupling on Native Weights:** By left-isometry equivariance, polar orthogonalization collapses onto an `r × d_max` strip while orthonormal transport (`Q_t = P_t^⊤ P_{t-1}`) rotates momentum smoothly across steps. Cumulative weight updates escape LoRA's static `r=64` ceiling—reaching **`270.4` signal modes** at `r=8` (`33.8× r`) and preserving `100.0%` of SFT modes across `SFT r=64 → RL r=8` rank contraction.
3. **Single-GPU Footprint & Zero-Drift vLLM Serving:** In-place BF16 stochastic-rounding Triton writebacks require zero adapter wrappers or FP32-to-BF16 merges, running 8B SFT in `23.2 GB`, 8B online Dr.GRPO RLVR in `43.6 GB`, **`0.0%` vLLM rollout overhead**, and **`0.00%` IS-ratio merge drift**.

![SubPolar Moving-Subspace Polar Geometry and Cross-Stage Gradient Spectral Dispersion](docs/assets/subpolar_overview.png)

---

## Quickstart (`SFT → RLVR → vLLM`)

```bash
git clone https://github.com/BellXP/subpolar.git
cd subpolar
pip install -e .                 # or pip install -e ".[dev,sft,eval]"
CUDA_VISIBLE_DEVICES=0 pytest -v # 60 CPU/GPU tests
```

### 1. Drop-In Full-Parameter `AutoModelForCausalLM` Post-Training (`SFT r=64 → RLVR r=8`)

```python
import torch
from transformers import AutoModelForCausalLM
from subpolar import LayerwiseStepController, build_subpolar_optimizer, summarize_state_bytes

model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-8B-Base", torch_dtype=torch.bfloat16).cuda()

# Stage 1 SFT (r=64, 373.5 MiB state, 23.5 GB peak); switch to rank=8, lr=1e-6 for Stage 2 RLVR
opt = build_subpolar_optimizer(
    model, lr=5e-5, rank=64, soft_spec_alpha=0.15, embed_opt="subpolar", vocab_rank=64
)
ctrl = LayerwiseStepController(opt, offload_grad_accum=False)  # in-place async layer-wise update
with ctrl.step_on_backward(armed=True):
    model(input_ids=batch_ids, labels=batch_ids).loss.backward()
opt.step()
ctrl.remove()
print(summarize_state_bytes(opt, model))
```

### 2. Zero-Overhead Serving of Released Checkpoints (`transformers` & `vLLM`)

```python
import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer

repo_id = "BellXP/SubPolar-RLVR-Checkpoints"
subfolder = "qwen3-8b/r1-zero/subpolar/r8-lr1e-6"

tok = AutoTokenizer.from_pretrained(repo_id, subfolder=subfolder)
model = AutoModelForCausalLM.from_pretrained(
    repo_id, subfolder=subfolder, torch_dtype=torch.bfloat16, device_map="auto"
)

# For native vLLM rollout (multi-checkpoint repos have no root config.json):
local_root = snapshot_download(repo_id=repo_id, allow_patterns=f"{subfolder}/*")
vllm_model_path = f"{local_root}/{subfolder}"
```

---

## Headline Results

All `v1.0` tables match the companion paper and [BellXP/SubPolar-Logs](https://huggingface.co/datasets/BellXP/SubPolar-Logs) verbatim; post-`v1.0` supplemental forgetting and `Math → Code` cascade tables are verified against raw JSON artifacts. Full multi-seed grids, per-benchmark breakdowns, `L=4096` VRAM matrices, and `2x2` ablations live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 1. Post-Training SFT: Reasoning Gain & Catastrophic-Forgetting Retention (`Qwen3-8B`)

| Optimizer (`Qwen3-8B` OT-114k SFT) | Math-5 (%) | MMLU-5 (%) | IFEval (%) | GSM8K-5 (%) | General-3 (%) | State (MiB) | Peak (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 36.60 | 76.19 | 37.89 | 80.44 | 64.84 | 62,490.4 | 105.8 |
| Muon (BF16) | 23.17 | 75.54 | 34.75 | **84.76** | 65.02 | 22,746.4 | 64.2 |
| APOLLO r=64 | **42.37** | 76.17 | 49.35 | 79.23 | 68.25 | 10,632.4 | 51.5 |
| LoRA r=64 | 26.41 | 75.24 | 19.22 | 77.26 | 57.24 | 1,332.0 | 25.1 |
| **SubPolar r=8** | 42.33 | **76.98** | 44.18 | 76.88 | 66.01 | **53.5** | **23.2** |
| **SubPolar r=64** | 41.59 | 76.54 | **50.46** | 82.03 | **69.68** | 373.5 | 23.5 |

- Bold marks the best value in each column (highest accuracy or smallest state/VRAM). Seed-1337 `OpenThoughts-114k` checkpoints (`Qwen3-8B-Base` step-0: `37.75%` Math-5, `68.09%` General-3); 3-seed `SubPolar` averages `41.72 ± 0.60%` (`r=8`) and `41.12 ± 0.40%` (`r=64`). `General-3` columns are post-`v1.0` supplemental offline evaluations; `Tulu-3`, `Qwen3-4B`, and `Llama-3.1-8B` SFT tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 2. Shared-Start `8B Math-RLVR → Code-RLVR` Cascade *(Post-`v1.0` Supplemental)*

All four arms start from the identical `qwen3-8b/r1-zero/subpolar/r8-lr1e-6` checkpoint (`Code-4`: `75.11%` `avg@4` / `85.06%` `pass@4`; `HumanEval+ pass@4`: `86.59%`; `Math-5`: `40.71%` `T=0.6` / `25.36%` `T=1.0`; `General-3`: `68.92%`) and run 200 `Dr.GRPO` steps (`kl_coef=0.0`, `seed=1337`) on `2,400` decontaminated `KodCode-Light-RL-10K` Python problems (`0` overlap with `HumanEval`/`HumanEval+`/`MBPP`/`MBPP+`).

| Optimizer (from `8b_rlvr_subpolar_r8`) | Code-4 `avg@4` (%) | Code-4 `pass@4` (%) | HumanEval+ `pass@4` (%) | Math-5 `T=0.6` (%) | Math-5 `T=1.0` (%) | General-3 (%) | State (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW-8bit (1e-6) | **77.49** | 85.77 | 88.41 | 41.36 | 33.91 | 68.54 | 22,953.4 |
| Muon (1e-6) | 76.98 | 85.80 | 89.02 | 41.53 | **37.03** | 68.52 | 16,122.4 |
| LoRA r=64 (1e-5) | 75.07 | 85.17 | 87.20 | 41.26 | 34.45 | **68.74** | 1,332.0 |
| **SubPolar r=8 (1e-6)** | 77.20 | **86.80** | **90.24** | **41.66** | 34.51 | 68.66 | **53.5** |

- Bold marks the best value in each column (highest accuracy or smallest optimizer state). Full `pass@1`, per-benchmark Code-4, and `Math-5` breakdowns are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

### 3. Online Dr.GRPO RLVR & SFT-to-RLVR Lifecycle (`v1.0` Paper Core)

| Regime and Optimizer | Math-5 `T=0.6` (%) | Math-5 `T=1.0` (%) | H_term | Skips | State (MiB) |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B R1-Zero, AdamW-8bit (1e-6) | 38.98 | 7.37 | 4.823 | 15.0 | 22,953.4 |
| Qwen3-8B R1-Zero, Muon (1e-6) | 39.93 | 22.42 | 0.130 | 0.0 | 22,746.4 |
| Qwen3-8B R1-Zero, LoRA r=64 (1e-5) | 40.40 | 19.11 | 0.292 | 1.0 | 1,332.0 |
| **Qwen3-8B R1-Zero, SubPolar r=64 (3e-6)** | **40.78** | 18.13 | 0.223 | 0.0 | 373.5 |
| **Qwen3-8B R1-Zero, SubPolar r=8 (1e-6)** | 40.71 | **25.36** | 0.180 | 0.0 | **53.5** |
| Qwen3-4B R1-Zero, AdamW (1e-6, n=3) | 36.40 ± 0.37 | 16.55 ± 6.65 | 0.259 | 1.0 | 30,689.0 |
| Qwen3-4B R1-Zero, Muon (1e-6) | **37.82** | **22.86** | 0.172 | 0.0 | 9,899.0 |
| Qwen3-4B R1-Zero, LoRA r=64 (1e-5, n=3) | 36.04 ± 0.65 | 17.25 ± 3.32 | 0.264 | 1.7 | 1,008.0 |
| **Qwen3-4B R1-Zero, SubPolar r=8 (1e-6, n=3)** | 35.93 ± 0.16 | 21.00 ± 0.97 | 0.191 | 0.0 | **37.7** |
| Qwen3-4B SFT to RLVR, AdamW (1e-6) | 31.69 | 28.71 | 0.095 | 0.0 | 30,689.0 |
| Qwen3-4B SFT to RLVR, LoRA r=64 (1e-5) | 31.82 | 29.08 | 0.232 | 1.0 | 1,008.0 |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=64 (1e-6)** | 33.53 | 28.10 | 0.311 | 1.0 | 272.4 |
| **Qwen3-4B SFT to RLVR, SubPolar r=64 to r=8 (1e-6)** | **34.02** | **29.42** | 0.233 | 1.0 | **37.7** |

- Bold marks the best `T=0.6` accuracy, `T=1.0` accuracy, and smallest optimizer state within each of the three regime blocks. Across all `n=33` `T=1.0`-evaluated runs, terminal entropy `H_term` anti-correlates with `T=1.0` accuracy (`Spearman ρ = -0.812, p = 9.91e-9`).

### 4. Pretraining Boundary & Online RL Serving Fidelity

| Optimizer (FineWeb-Edu Pretraining) | 150M Loss (n=3) | 400M Loss | 1.3B Loss | 1.3B ZS-6 (%) | 1.3B Hid (MiB) | 1.3B Tot (MiB) |
|---|---:|---:|---:|---:|---:|---:|
| Muon / Muon-8bit | **3.0458 ± 0.0007** | **2.7340** | **2.4710** | 61.44 | 1,033.7 | 5,782.5 |
| AdamW-8bit (beta2=0.95) | 3.0928 ± 0.0012 | 2.7617 | 2.4950 | 61.12 | 2,096.3 | 3,302.0 |
| AdamW (beta2=0.999) | 3.1093 ± 0.0023 | 2.7629 | 2.4886 | **61.55** | 8,256.0 | 13,004.8 |
| **SubPolar r=d/2** | 3.0889 ± 0.0023 | 2.7847 | 2.5086 | 60.51 | 1,584.6 | 1,586.6 |
| FIRA r=d/4 | 3.1853 ± 0.0022 | 2.8699 | 2.6045 | 58.12 | 2,880.0 | 7,628.8 |
| **SubPolar r=d/4** | 3.2039 ± 0.0006 | 2.8760 | 2.5933 | 57.38 | **852.3** | **854.3** |

| Online RL Serving Path | 4B vLLM Overhead (%) | 8B vLLM Overhead (%) | p99 IS-Ratio Drift (%) | Max IS-Ratio Drift (%) |
|---|---:|---:|---:|---:|
| LoRA r=16 (Punica + FP32-to-BF16 merge) | 19.9 | 17.6 | 17.17 | 42.95 |
| LoRA r=64 (Punica + FP32-to-BF16 merge) | 19.5 | 17.1 | 16.18 | 63.40 |
| **SubPolar (Native in-place updates)** | **0.0** | **0.0** | **0.00** | **0.00** |

- Bold marks the lowest loss, highest ZS-6, smallest state, lowest rollout overhead, and lowest drift in each column. Full `L=2048`/`L=4096` footprint and throughput tables are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

---

## Release and Checkpoint Zoo

| Artifact | Location / Ref | Scope | Count / Size | License |
|---|---|---|---|---|
| **Code Release (`v1.0`)** | `main` / [`v1.0`](https://github.com/BellXP/subpolar/tree/v1.0) | PyTorch & Triton optimizer, baselines, training/eval harnesses, probes | Full package + 60 tests | MIT |
| **SFT Checkpoints** | [BellXP/SubPolar-SFT-Checkpoints](https://huggingface.co/BellXP/SubPolar-SFT-Checkpoints) | OpenThoughts-114k & Tulu-3 on Qwen3-4B / 8B & Llama-3.1-8B | 21 checkpoints (268.28 GB) | Apache-2.0 / Llama 3.1 |
| **RLVR Checkpoints** | [BellXP/SubPolar-RLVR-Checkpoints](https://huggingface.co/BellXP/SubPolar-RLVR-Checkpoints) | Dr.GRPO R1-Zero, SFT-to-RLVR & 8B Math-to-Code Cascade on Qwen3-4B / 8B | 31 checkpoints (341.45 GB) | Apache-2.0 |
| **Pretrain Checkpoints** | [BellXP/SubPolar-Pretrain-Checkpoints](https://huggingface.co/BellXP/SubPolar-Pretrain-Checkpoints) | FineWeb-Edu Qwen3-150M / 400M / 1.3B & 2x2 transport ablations | 39 checkpoints (38.27 GB) | Apache-2.0 |
| **Campaign Telemetry Logs** | [BellXP/SubPolar-Logs](https://huggingface.co/datasets/BellXP/SubPolar-Logs) | Complete JSON / JSONL / CSV curves, evals, spectra, and logs | 1,284 artifacts (146.57 MiB) | MIT |

## Documentation & License

- **Docs:** [docs/BENCHMARKS.md](docs/BENCHMARKS.md) (full multi-seed, forgetting, cascade & footprint tables), [docs/DESIGN.md](docs/DESIGN.md) (algorithm & Triton kernels), [docs/REPRODUCE.md](docs/REPRODUCE.md) (end-to-end commands), and standalone `docs/assets/figure_data.json`.
- **License:** Code is released under the [MIT License](LICENSE). Model checkpoints follow their base-model licenses (`Apache-2.0` for Qwen3; Meta Llama 3.1 Community License Agreement for Llama-3.1-8B).

## Citation

```bibtex
@article{xu2026subpolar,
  title={SubPolar: Moving-Subspace Polar Optimization Across Language Model Training},
  author={Xu, Peng and Sun, Jiacheng},
  journal={Preprint},
  year={2026},
  url={https://github.com/BellXP/subpolar}
}
```
