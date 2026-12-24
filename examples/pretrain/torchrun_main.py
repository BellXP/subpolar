import os
import time
import json
import random
import argparse
from pathlib import Path
import numpy as np
import glob
import torch
import torch.nn as nn
import torch.utils.data
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    StateDictType,
    FullStateDictConfig,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy
from torch.distributed.device_mesh import init_device_mesh

import transformers
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
from transformers import LlamaForCausalLM as HF_LlamaForCausalLM

import math

from tqdm import tqdm
from loguru import logger

import sys as _sys
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(os.path.dirname(_THIS_DIR))
for _p in (_REPO_ROOT, _THIS_DIR, os.path.join(_REPO_ROOT, "third_party", "poet")):
    if _p not in _sys.path:
        _sys.path.insert(0, _p)

from peft_pretraining import training_utils, args_utils
from peft_pretraining.modeling_llama import LlamaForCausalLM

from subpolar.optim import (
    BF16SRAdamW,
    FactoredBF16SRAdafactor,
    MultiOpt,
    SubPolar,
    forward_causal_lm_chunked_ce,
    norm_1d_params,
    vocab_2d_params,
)
from subpolar.baselines import (
    ApolloAdamW,
    Blockwise8bitAdamW,
    FiraAdamW,
    GaLore2AdamW,
    GaLoreAdamW,
    MuonOptimized,
    QuantizedMuon,
    ScaleOptimizer,
)


def _import_poet():
    """Lazily import third_party/poet only when --optimizer poet / q_poet is requested."""
    from poet_torch import (
        POETConfig,
        QPOETConfig,
        POETModel,
        POETLinear,
        QPOETLinear,
        get_poet_optimizer,
        calc_poet_grad_clipping_value,
    )
    from poet_torch.utils.model_utils import get_poet_params
    return (
        POETConfig, QPOETConfig, POETModel, POETLinear, QPOETLinear,
        get_poet_optimizer, calc_poet_grad_clipping_value, get_poet_params,
    )

transformers.logging.set_verbosity_error()


class PretokenizedBatchIterator:
    """Deterministic CPU-seeded batch sampler over a uint16 memmap token array."""

    def __init__(self, arr: np.memmap, batch_size: int, max_length: int, seed: int):
        self.arr = arr
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.max_start = len(arr) - self.max_length - 1
        if self.max_start <= 0:
            raise ValueError(f"Train memmap length {len(arr)} too small for max_length={max_length}")
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(int(seed))

    def __iter__(self):
        return self

    def __next__(self):
        ix = torch.randint(0, self.max_start, (self.batch_size,), generator=self.gen).tolist()
        x_np = np.stack([self.arr[i : i + self.max_length] for i in ix]).astype(np.int64)
        x = torch.from_numpy(x_np)
        return {"input_ids": x, "attention_mask": torch.ones_like(x)}


def load_local_data(split='train', max_samples=None, seed=42):
    """Load local C4 data with reproducible shuffling."""
    import datasets
    from datasets import Features, Value

    features = Features({
        'text': Value('string'),
        'timestamp': Value('string'),
        'url': Value('string')
    })

    data_dir = "./c4/en"
    cache_dir = os.environ.get("SUBPOLAR_CACHE_DIR", "./data/c4_cache")

    all_files = sorted(glob.glob(os.path.join(data_dir, f"c4-{split}.*.json.gz")))

    if not all_files:
        logger.warning(f"No files found in {data_dir}, falling back to streaming")
        return None

    random.seed(seed)
    random.shuffle(all_files)

    if split == 'validation':
        max_samples = None

    collected_datasets = []
    total_samples = 0
    files_used = 0

    for file_path in all_files:
        try:
            file_size = os.path.getsize(file_path)
            logger.info(f"File size: {file_size/1024/1024:.2f} MB")
            try:
                file_dataset = datasets.load_dataset(
                    "json",
                    data_files=file_path,
                    features=features,
                    streaming=False,
                    cache_dir=cache_dir,
                    num_proc=16
                )
            except Exception as inner_e:
                logger.error(f"Dataset loading error for {file_path}: {str(inner_e)}")
                continue

            file_samples = len(file_dataset['train'])
            files_used += 1
            collected_datasets.append(file_dataset['train'])
            total_samples += file_samples
            logger.info(f"Loaded file {files_used}: {file_path} with {file_samples} samples. Total: {total_samples}")
            if max_samples is not None and total_samples >= max_samples:
                logger.info(f"Reached target of {max_samples} samples after loading {files_used} files")
                break
        except Exception as e:
            logger.warning(f"Error loading file {file_path}: {e}. Skipping.")

    if collected_datasets:
        combined_dataset = datasets.concatenate_datasets(collected_datasets)
        combined_dataset = combined_dataset.shuffle(seed=seed)
        logger.info(f"Final dataset has {len(combined_dataset)} samples from {files_used} files")
        return combined_dataset
    else:
        raise ValueError("Failed to load any valid files")


def parse_args(args):
    parser = argparse.ArgumentParser()

    parser.add_argument("--model_config", type=str, required=True)
    parser.add_argument("--use_hf_model", default=False, action="store_true")
    parser.add_argument("--continue_from", type=str, default=None)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--gradient_accumulation", type=int, default=None)
    parser.add_argument("--total_batch_size", type=int, default=None)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--optimizer", default="Adam")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--scheduler", type=str, default="cosine", choices=["linear", "cosine", "cosine_restarts", "wsd"])
    parser.add_argument("--min_lr_ratio", type=float, default=0.1)
    parser.add_argument("--num_stable_steps", type=int, default=None)
    parser.add_argument("--activation_checkpointing", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_steps", type=int, default=1_000)
    parser.add_argument("--eval_every", type=int, default=5_000)
    parser.add_argument("--num_training_steps", type=int, default=10_000,
                        help="Number of **update steps** to train for. "
                             "Notice that gradient accumulation is taken into account.")
    parser.add_argument("--max_train_tokens", type=training_utils.max_train_tokens_to_number, default=None,
                        help="Number of tokens to train on. Overwrites num_training_steps. "
                             "You can use M and B suffixes, e.g. 100M or 1B.")
    parser.add_argument("--save_every", type=int, default=10_000)
    parser.add_argument("--save_dir", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--tags", type=str, default=None)
    parser.add_argument("--dtype", type=str, default="bfloat16" if torch.cuda.is_bf16_supported() else "float32")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", type=str, default="test")
    parser.add_argument("--grad_clipping", type=float, default=0.0)
    # beta1 for adafactor
    parser.add_argument("--beta1", type=float, default=0.0)
    # beta2 for AdamW
    parser.add_argument("--beta2", type=float, default=0.95)

    # POET parameters
    parser.add_argument("--poet_lr", type=float, default=1e-4)
    parser.add_argument("--poet_merge_interval", type=int, default=200, help="Merge-then-reinitialize interval")
    parser.add_argument("--poet_block_size", type=int, default=256)
    parser.add_argument("--poet_mem_efficient_mode", action="store_true")
    parser.add_argument("--gd_warmup_steps", type=int, default=2000)
    parser.add_argument("--poet_balance_lr", action="store_true")
    parser.add_argument("--poet_use_rmsnorm", action="store_true")

    # POET-XQ parameters
    parser.add_argument("--weight_bits", type=int, default=8)
    parser.add_argument("--weight_group_size", type=int, default=256)

    # SubPolar parameters
    parser.add_argument("--subpolar_rank", type=int, default=128)
    parser.add_argument("--subpolar_rank_rule", type=str, default="fixed", choices=["fixed", "parity"])
    parser.add_argument("--subpolar_beta1", type=float, default=0.9)
    parser.add_argument("--subpolar_exploration_alpha", type=float, default=0.05)
    parser.add_argument("--subpolar_rms_target", type=float, default=0.2)
    parser.add_argument("--subpolar_scale_mode", type=str, default="spectral", choices=["spectral", "rms"])
    parser.add_argument("--subpolar_bf16_state", type=int, default=1)
    parser.add_argument("--subpolar_wd_in_fp32", type=int, default=1)
    parser.add_argument("--subpolar_sr", type=int, default=1)
    parser.add_argument("--subpolar_soft_spec_alpha", type=float, default=0.0)
    parser.add_argument("--subpolar_ortho_residual_beta", type=float, default=0.0)
    parser.add_argument("--subpolar_ns1_realign", type=int, default=1)
    parser.add_argument("--subpolar_update_gap", type=int, default=1)
    parser.add_argument("--subpolar_transport", type=int, default=1)

    # GaLore parameters
    parser.add_argument("--galore_rank", type=int, default=128)
    parser.add_argument("--galore_update_proj_gap", type=int, default=200)
    parser.add_argument("--galore_scale", type=float, default=0.25)
    parser.add_argument("--galore_proj_type", type=str, default="std")
    parser.add_argument("--galore_state_dtype", type=str, default="fp32")

    # APOLLO / APOLLO-Mini parameters
    parser.add_argument("--apollo_rank", type=int, default=None)
    parser.add_argument("--apollo_update_proj_gap", type=int, default=200)
    parser.add_argument("--apollo_scale", type=float, default=None)
    parser.add_argument("--apollo_scale_type", type=str, default=None, choices=["channel", "tensor"])
    parser.add_argument("--apollo_proj", type=str, default="random", choices=["random", "svd"])
    parser.add_argument("--apollo_proj_type", type=str, default="std")
    parser.add_argument("--apollo_scale_front", action="store_true")
    parser.add_argument("--apollo_disable_nl", action="store_true")
    parser.add_argument("--apollo_state_dtype", type=str, default="fp32")
    parser.add_argument("--apollo_seed", type=int, default=0)

    # Shared BF16 precision & auxiliary AdamW LR fairness flags (opt-in; preserves upstream defaults)
    parser.add_argument(
        "--bf16_wd32_sr",
        action="store_true",
        help="Enable FP32-tile decoupled weight decay + unbiased BF16 stochastic rounding on master weights.",
    )
    parser.add_argument(
        "--aux_adamw_lr",
        "--non2d_lr",
        dest="non2d_lr",
        type=float,
        default=None,
        help="Decoupled learning rate for auxiliary AdamW params (vocab embed_tokens/lm_head + 1D norms/biases).",
    )

    # Offline pretokenized uint16 memmap & telemetry flags
    parser.add_argument("--pretokenized_bin", type=str, default=None)
    parser.add_argument("--pretokenized_val_bin", type=str, default=None)
    parser.add_argument("--bin_dtype", type=str, default="auto", choices=["auto", "uint16", "uint32"])
    parser.add_argument("--chunked_ce", type=int, default=1, choices=[0, 1])
    parser.add_argument(
        "--embed_opt",
        type=str,
        default="adamw",
        choices=["adamw", "freeze", "subpolar", "adafactor", "adafactor_nolr"],
    )
    parser.add_argument("--vocab_lr", "--embed_lr", dest="vocab_lr", type=float, default=None)
    parser.add_argument("--vocab_rank", "--embed_rank", dest="vocab_rank", type=int, default=64)
    parser.add_argument("--vocab_soft_spec_alpha", type=float, default=0.15)
    parser.add_argument("--val_tokens", type=int, default=20_000_000)
    parser.add_argument("--eval_tokens", type=int, default=2_097_152)
    parser.add_argument("--metrics_jsonl", type=str, default=None)
    parser.add_argument("--summary_json", type=str, default=None)
    parser.add_argument("--no_compile", default=False, action="store_true")
    parser.add_argument("--no_save_checkpoint", default=False, action="store_true")
    parser.add_argument("--eval_at_step0", default=False, action="store_true")
    parser.add_argument("--log_every", type=int, default=100)

    # disable ddp, single_gpu
    parser.add_argument("--single_gpu", default=False, action="store_true")

    args = parser.parse_args(args)

    args = args_utils.check_args_torchrun_main(args)
    return args


def _get_hidden_2d_linear_modules(raw_model: nn.Module):
    """Return list of (name, module) for hidden attn/mlp linear or POETLinear layers."""
    target_keys = ("attn", "mlp")
    linear_types = (nn.Linear,)
    if "poet_torch" in _sys.modules:
        _, _, _, POETLinear, QPOETLinear, _, _, _ = _import_poet()
        linear_types = (nn.Linear, POETLinear, QPOETLinear)
    out = []
    for module_name, module in raw_model.named_modules():
        if isinstance(module, linear_types) and any(k in module_name for k in target_keys):
            out.append((module_name, module))
    return out


def _select_svd_probe_modules(raw_model: nn.Module):
    """Select 9 representative hidden matrices: layers [0, mid, last] x {q_proj, o_proj, down_proj}."""
    layers = getattr(getattr(raw_model, "model", raw_model), "layers", None)
    if layers is None or len(layers) == 0:
        return {}
    n_layers = len(layers)
    probe_layers = sorted({0, n_layers // 2, n_layers - 1})
    probe_projs = ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")
    probes = {}
    for layer_idx in probe_layers:
        layer = layers[layer_idx]
        for proj_path in probe_projs:
            mod = layer
            ok = True
            for attr in proj_path.split("."):
                if hasattr(mod, attr):
                    mod = getattr(mod, attr)
                else:
                    ok = False
                    break
            if ok and (hasattr(mod, "get_effective_weight") or hasattr(mod, "weight")):
                probes[f"model.layers.{layer_idx}.{proj_path}"] = mod
    return probes


@torch.no_grad()
def compute_svd_probes(raw_model: nn.Module, device, ref_singular_values=None):
    """Compute POET-style SVD metrics over 9 representative hidden matrices."""
    probes = _select_svd_probe_modules(raw_model)
    if not probes:
        return {}, {}

    sv_map = {}
    entropies = []
    eff_ranks = []
    spec_norms = []
    sv_distortions = []
    per_probe = {}

    for name, mod in sorted(probes.items()):
        if hasattr(mod, "get_effective_weight"):
            w = mod.get_effective_weight().detach().to(device=device, dtype=torch.float32)
        else:
            w = mod.weight.detach().to(device=device, dtype=torch.float32)

        s = torch.linalg.svdvals(w)
        s_pos = s.clamp_min(0.0)
        s_sum = s_pos.sum().clamp_min(1e-12)
        p = s_pos / s_sum
        entropy = float((-(p * p.clamp_min(1e-12).log()).sum()).item())
        eff_rank = float(math.exp(entropy))
        spec_norm = float(s[0].item())

        rec = {
            "svd_entropy": round(entropy, 6),
            "eff_rank": round(eff_rank, 3),
            "spectral_norm": round(spec_norm, 6),
        }
        entropies.append(entropy)
        eff_ranks.append(eff_rank)
        spec_norms.append(spec_norm)

        if ref_singular_values is not None and name in ref_singular_values:
            s0 = ref_singular_values[name].to(device=device, dtype=torch.float32)
            dist_val = float(
                (torch.linalg.vector_norm(s - s0) / torch.linalg.vector_norm(s0).clamp_min(1e-12)).item()
            )
            rec["sv_distortion"] = round(dist_val, 6)
            sv_distortions.append(dist_val)

        per_probe[name] = rec
        sv_map[name] = s.detach().cpu()
        del w, s

    summary = {
        "num_probes": len(per_probe),
        "mean_svd_entropy": round(sum(entropies) / len(entropies), 6),
        "mean_eff_rank": round(sum(eff_ranks) / len(eff_ranks), 3),
        "mean_spectral_norm": round(sum(spec_norms) / len(spec_norms), 6),
    }
    if sv_distortions:
        summary["mean_sv_distortion"] = round(sum(sv_distortions) / len(sv_distortions), 6)
    summary["per_probe"] = per_probe
    return summary, sv_map


def compute_state_memory_stats(optimizer, optimizer_name: str, hidden_2d_params, poet_params, vocab_params=None):
    """Return exact 2D, vocab, and total optimizer state bytes (MultiOpt-safe)."""
    opt_lower = optimizer_name.lower()
    sub_opts = optimizer.opts if isinstance(optimizer, MultiOpt) else [optimizer]

    total_opt_bytes = 0
    for o in sub_opts:
        for st in o.state.values():
            if isinstance(st, dict):
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        total_opt_bytes += v.numel() * v.element_size()

    vocab_ids = {id(p) for p in (vocab_params or [])}
    vocab_state_bytes = 0
    seen_vocab = set()
    for o in sub_opts:
        for p, st in o.state.items():
            pid = id(p)
            if pid in vocab_ids and pid not in seen_vocab and isinstance(st, dict):
                seen_vocab.add(pid)
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        vocab_state_bytes += v.numel() * v.element_size()

    poet_oft_param_bytes = 0
    poet_oft_opt_bytes = 0

    if opt_lower in ("poet", "q_poet"):
        for p in poet_params:
            poet_oft_param_bytes += p.numel() * p.element_size()
            st = optimizer.state.get(p)
            if isinstance(st, dict):
                for v in st.values():
                    if isinstance(v, torch.Tensor):
                        poet_oft_opt_bytes += v.numel() * v.element_size()
        state_2d_bytes = poet_oft_param_bytes + poet_oft_opt_bytes
        total_opt_bytes += poet_oft_param_bytes
    elif isinstance(optimizer, MultiOpt):
        if hasattr(optimizer.main, "get_2d_state_bytes"):
            state_2d_bytes = int(optimizer.main.get_2d_state_bytes())
        else:
            state_2d_bytes = 0
            for st in optimizer.main.state.values():
                if isinstance(st, dict):
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            state_2d_bytes += v.numel() * v.element_size()
    elif hasattr(optimizer, "get_2d_state_bytes"):
        state_2d_bytes = int(optimizer.get_2d_state_bytes())
    else:
        state_2d_bytes = 0
        hid_ids = {id(p) for p in hidden_2d_params}
        for o in sub_opts:
            for p, st in o.state.items():
                if id(p) in hid_ids and isinstance(st, dict):
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            state_2d_bytes += v.numel() * v.element_size()

    return {
        "state_2d_bytes": int(state_2d_bytes),
        "state_2d_mb": round(state_2d_bytes / (1024.0 * 1024.0), 4),
        "vocab_state_bytes": int(vocab_state_bytes),
        "total_state_bytes": int(total_opt_bytes),
        "total_opt_state_bytes": int(total_opt_bytes),
        "total_opt_state_mb": round(total_opt_bytes / (1024.0 * 1024.0), 4),
        "poet_oft_param_mb": round(poet_oft_param_bytes / (1024.0 * 1024.0), 4),
        "poet_oft_opt_mb": round(poet_oft_opt_bytes / (1024.0 * 1024.0), 4),
    }


def build_optimizer(model, poet_config, hidden_2d_params, trainable_params, args, hidden_2d_named=None, raw_model_ref=None):
    """Construct the requested optimizer with canonical parameter-group ordering and --embed_opt routing."""
    opt_lower = args.optimizer.lower()
    non2d_lr_cfg = getattr(args, "non2d_lr", None)
    non2d_lr = float(non2d_lr_cfg) if non2d_lr_cfg is not None else float(args.lr)
    bf16_wd32_sr = bool(getattr(args, "bf16_wd32_sr", False))
    embed_opt = str(getattr(args, "embed_opt", "adamw")).lower()
    if embed_opt == "adafactor":
        embed_opt = "adafactor_nolr"
    if embed_opt not in ("adamw", "freeze", "subpolar", "adafactor_nolr"):
        raise ValueError(f"Unknown embed_opt: {embed_opt!r}")
    v_lr_cfg = getattr(args, "vocab_lr", None)
    v_lr = float(v_lr_cfg) if v_lr_cfg is not None else non2d_lr
    v_rank = int(getattr(args, "vocab_rank", 64))
    v_ssa = float(getattr(args, "vocab_soft_spec_alpha", 0.15))
    beta2 = float(getattr(args, "beta2", 0.95))
    ortho_beta = float(getattr(args, "subpolar_ortho_residual_beta", 0.0))

    if opt_lower in ("poet", "q_poet"):
        _, _, _, _, _, get_poet_optimizer, _, _ = _import_poet()
        optimizer = get_poet_optimizer(model, poet_config)
        if bf16_wd32_sr:
            optimizer.wd_in_fp32 = True
            optimizer.stochastic_rounding = True
            optimizer.fp32_state = True
            optimizer.sr_seed = int(args.seed)
        if non2d_lr_cfg is not None:
            for g in optimizer.param_groups:
                if not g.get("use_poet", False):
                    g["lr"] = non2d_lr
        return optimizer

    use_multi_vocab = (
        embed_opt != "adamw"
        or v_lr_cfg is not None
        or opt_lower in ("galore2", "fira", "scale")
    )

    if not use_multi_vocab:
        if opt_lower == "muon":
            muon_params = list(hidden_2d_params)
            id_muon_params = {id(p) for p in muon_params}
            adamw_params = [p for p in model.parameters() if p.requires_grad and id(p) not in id_muon_params]
            return MuonOptimized(
                lr=args.lr,
                wd=args.weight_decay,
                muon_params=muon_params,
                adamw_params=adamw_params,
                adamw_lr=float(non2d_lr_cfg) if non2d_lr_cfg is not None else None,
                wd_in_fp32=bf16_wd32_sr,
                stochastic_rounding=bf16_wd32_sr,
                sr_seed=int(args.seed),
            )
        if opt_lower == "muon8bit":
            muon_params = list(hidden_2d_params)
            id_muon_params = {id(p) for p in muon_params}
            adamw_params = [p for p in model.parameters() if p.requires_grad and id(p) not in id_muon_params]
            return QuantizedMuon(
                lr=args.lr,
                wd=args.weight_decay,
                muon_params=muon_params,
                adamw_params=adamw_params,
                adamw_lr=float(non2d_lr_cfg) if non2d_lr_cfg is not None else None,
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=int(args.seed),
            )
        if opt_lower == "subpolar":
            sp_params = list(hidden_2d_params)
            id_sp_params = {id(p) for p in sp_params}
            reg_decay, reg_nodecay = [], []
            for name, p in model.named_parameters():
                if not p.requires_grad or id(p) in id_sp_params:
                    continue
                if p.ndim >= 2 and not name.endswith("bias"):
                    reg_decay.append(p)
                else:
                    reg_nodecay.append(p)
            param_groups = [
                {"params": sp_params, "use_subpolar": True, "lr": args.lr, "weight_decay": args.weight_decay},
                {"params": reg_decay, "use_subpolar": False, "lr": non2d_lr, "weight_decay": args.weight_decay},
                {"params": reg_nodecay, "use_subpolar": False, "lr": non2d_lr, "weight_decay": 0.0},
            ]
            param_groups = [g for g in param_groups if len(g["params"]) > 0]
            return SubPolar(
                param_groups,
                lr=args.lr,
                rank=args.subpolar_rank,
                beta1=args.subpolar_beta1,
                exploration_alpha=args.subpolar_exploration_alpha,
                weight_decay=args.weight_decay,
                rms_target=args.subpolar_rms_target,
                scale_mode=args.subpolar_scale_mode,
                aux_adamw_lr=non2d_lr,
                seed=args.seed,
                track_stats=False,
                bf16_state=bool(args.subpolar_bf16_state),
                stochastic_rounding=bool(args.subpolar_sr) or bf16_wd32_sr,
                rank_rule=args.subpolar_rank_rule,
                wd_in_fp32=bool(args.subpolar_wd_in_fp32) or bf16_wd32_sr,
                soft_spec_alpha=float(args.subpolar_soft_spec_alpha),
                ortho_residual_beta=ortho_beta,
            )
        if opt_lower == "galore":
            id_hidden_2d = {id(p) for p in hidden_2d_params}
            regular_params = [p for p in trainable_params if id(p) not in id_hidden_2d]
            lowrank_params = [p for p in trainable_params if id(p) in id_hidden_2d]
            groups = [
                {"params": regular_params, "lr": non2d_lr},
                {
                    "params": lowrank_params,
                    "lr": args.lr,
                    "rank": int(args.galore_rank),
                    "update_proj_gap": int(args.galore_update_proj_gap),
                    "scale": float(args.galore_scale),
                    "proj_type": str(args.galore_proj_type),
                },
            ]
            groups = [g for g in groups if len(g["params"]) > 0]
            return GaLoreAdamW(
                groups,
                lr=args.lr,
                betas=(0.9, 0.999),
                eps=1e-6,
                weight_decay=args.weight_decay,
                correct_bias=True,
                state_dtype=args.galore_state_dtype,
                wd_in_fp32=bf16_wd32_sr,
                stochastic_rounding=bf16_wd32_sr,
                sr_seed=args.seed,
            )
        if opt_lower in ("apollo", "apollo_mini"):
            is_mini = opt_lower == "apollo_mini"
            rank = int(args.apollo_rank) if args.apollo_rank is not None else (1 if is_mini else 128)
            scale = float(args.apollo_scale) if args.apollo_scale is not None else (128.0 if is_mini else 1.0)
            scale_type = args.apollo_scale_type if args.apollo_scale_type is not None else ("tensor" if is_mini else "channel")
            scale_front = bool(args.apollo_scale_front) or is_mini
            id_hidden_2d = {id(p) for p in hidden_2d_params}
            regular_params = [p for p in trainable_params if id(p) not in id_hidden_2d]
            lowrank_params = [p for p in trainable_params if id(p) in id_hidden_2d]
            groups = [
                {"params": regular_params, "lr": non2d_lr},
                {
                    "params": lowrank_params,
                    "lr": args.lr,
                    "rank": rank,
                    "update_proj_gap": int(args.apollo_update_proj_gap),
                    "scale": scale,
                    "scale_type": scale_type,
                    "proj": str(args.apollo_proj),
                    "proj_type": str(args.apollo_proj_type),
                },
            ]
            groups = [g for g in groups if len(g["params"]) > 0]
            return ApolloAdamW(
                groups,
                lr=args.lr,
                betas=(0.9, 0.999),
                eps=1e-6,
                weight_decay=args.weight_decay,
                correct_bias=True,
                scale_front=scale_front,
                disable_nl=bool(args.apollo_disable_nl),
                seed=int(args.apollo_seed),
                state_dtype=args.apollo_state_dtype,
                wd_in_fp32=bf16_wd32_sr,
                stochastic_rounding=bf16_wd32_sr,
                sr_seed=args.seed,
            )
        if opt_lower == "adamw":
            if non2d_lr_cfg is not None:
                id_hidden_2d = {id(p) for p in hidden_2d_params}
                p_2d = [p for p in trainable_params if id(p) in id_hidden_2d]
                p_other = [p for p in trainable_params if id(p) not in id_hidden_2d]
                adamw_groups = [g for g in [{"params": p_2d, "lr": args.lr}, {"params": p_other, "lr": non2d_lr}] if g["params"]]
            else:
                adamw_groups = trainable_params
            if bf16_wd32_sr:
                return BF16SRAdamW(
                    adamw_groups,
                    lr=args.lr,
                    betas=(0.9, 0.999),
                    eps=1e-8,
                    weight_decay=args.weight_decay,
                    wd_in_fp32=True,
                    stochastic_rounding=True,
                    sr_seed=int(args.seed),
                )
            return torch.optim.AdamW(adamw_groups, lr=args.lr, weight_decay=args.weight_decay)
        if opt_lower == "adamw8bit":
            if non2d_lr_cfg is not None:
                id_hidden_2d = {id(p) for p in hidden_2d_params}
                p_2d = [p for p in trainable_params if id(p) in id_hidden_2d]
                p_other = [p for p in trainable_params if id(p) not in id_hidden_2d]
                adamw_groups = [g for g in [{"params": p_2d, "lr": args.lr}, {"params": p_other, "lr": non2d_lr}] if g["params"]]
            else:
                adamw_groups = trainable_params
            return Blockwise8bitAdamW(
                adamw_groups,
                lr=args.lr,
                betas=(0.9, beta2),
                eps=1e-8,
                weight_decay=args.weight_decay,
                wd_in_fp32=True,
                stochastic_rounding=True,
                sr_seed=int(args.seed),
            )

    # MultiOpt routing path (custom --embed_opt, --vocab_lr, or galore2 / fira / scale)
    raw_ref = raw_model_ref if raw_model_ref is not None else model
    hid_named = hidden_2d_named if hidden_2d_named is not None else _get_hidden_2d_linear_modules(raw_ref)
    v_params = vocab_2d_params(raw_ref, hid_named, include_frozen=False)
    n1d_params = norm_1d_params(raw_ref, hid_named, v_params)
    hid_list = list(hidden_2d_params)

    vocab_opt = None
    if embed_opt == "freeze":
        for p in v_params:
            p.requires_grad_(False)
    elif embed_opt == "subpolar" and v_params:
        vocab_opt = SubPolar(
            [
                dict(
                    params=v_params,
                    use_subpolar=True,
                    lr=v_lr,
                    rank=v_rank,
                    rank_rule="fixed",
                    rms_target=0.2,
                    weight_decay=args.weight_decay,
                    beta1=args.subpolar_beta1,
                    scale_mode="spectral",
                    exploration_alpha=0.05,
                    soft_spec_alpha=v_ssa,
                )
            ],
            lr=v_lr,
            weight_decay=args.weight_decay,
            seed=int(args.seed) + 31,
            track_stats=False,
            bf16_state=True,
            wd_in_fp32=True,
            stochastic_rounding=True,
            soft_spec_alpha=v_ssa,
        )
    elif embed_opt == "adafactor_nolr" and v_params:
        vocab_opt = FactoredBF16SRAdafactor(
            v_params,
            lr=v_lr,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed) + 31,
        )
    elif embed_opt == "adamw" and v_params:
        vocab_opt = BF16SRAdamW(
            v_params,
            lr=v_lr,
            betas=(0.9, beta2),
            eps=1e-8,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed) + 31,
        )

    aux_opt = (
        BF16SRAdamW(
            n1d_params,
            lr=non2d_lr,
            betas=(0.9, beta2),
            eps=1e-8,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed) + 17,
        )
        if n1d_params
        else None
    )

    if opt_lower == "subpolar":
        main_opt = SubPolar(
            [{"params": hid_list, "use_subpolar": True, "lr": args.lr, "weight_decay": args.weight_decay}],
            lr=args.lr,
            rank=args.subpolar_rank,
            beta1=args.subpolar_beta1,
            exploration_alpha=args.subpolar_exploration_alpha,
            weight_decay=args.weight_decay,
            rms_target=args.subpolar_rms_target,
            scale_mode=args.subpolar_scale_mode,
            seed=args.seed,
            track_stats=False,
            bf16_state=bool(args.subpolar_bf16_state),
            stochastic_rounding=bool(args.subpolar_sr) or bf16_wd32_sr,
            rank_rule=args.subpolar_rank_rule,
            wd_in_fp32=bool(args.subpolar_wd_in_fp32) or bf16_wd32_sr,
            soft_spec_alpha=float(args.subpolar_soft_spec_alpha),
            ortho_residual_beta=ortho_beta,
            enable_ns1_realign=bool(args.subpolar_ns1_realign),
            subspace_update_interval=int(args.subpolar_update_gap),
            enable_subspace_transport=bool(args.subpolar_transport),
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)
    if opt_lower in ("adamw", "adamw8bit"):
        cls = Blockwise8bitAdamW if opt_lower == "adamw8bit" else BF16SRAdamW
        main_opt = cls(
            hid_list,
            lr=args.lr,
            betas=(0.9, beta2),
            eps=1e-8,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed),
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)
    if opt_lower in ("muon", "muon8bit"):
        cls = QuantizedMuon if opt_lower == "muon8bit" else MuonOptimized
        main_opt = cls(
            lr=args.lr,
            wd=args.weight_decay,
            muon_params=hid_list,
            adamw_params=[],
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed),
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)
    if opt_lower in ("galore", "galore2", "fira"):
        cls = {"galore": GaLoreAdamW, "galore2": GaLore2AdamW, "fira": FiraAdamW}[opt_lower]
        main_opt = cls(
            [
                {
                    "params": hid_list,
                    "lr": args.lr,
                    "rank": int(args.galore_rank),
                    "update_proj_gap": int(args.galore_update_proj_gap),
                    "scale": float(args.galore_scale),
                    "proj_type": str(args.galore_proj_type),
                }
            ],
            lr=args.lr,
            betas=(0.9, 0.999),
            eps=1e-6,
            weight_decay=args.weight_decay,
            correct_bias=True,
            state_dtype=args.galore_state_dtype,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed),
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)
    if opt_lower in ("apollo", "apollo_mini"):
        is_mini = opt_lower == "apollo_mini"
        rank = int(args.apollo_rank) if args.apollo_rank is not None else (1 if is_mini else 128)
        scale = float(args.apollo_scale) if args.apollo_scale is not None else (128.0 if is_mini else 1.0)
        scale_type = args.apollo_scale_type if args.apollo_scale_type is not None else ("tensor" if is_mini else "channel")
        scale_front = bool(args.apollo_scale_front) or is_mini
        main_opt = ApolloAdamW(
            [
                {
                    "params": hid_list,
                    "lr": args.lr,
                    "rank": rank,
                    "update_proj_gap": int(args.apollo_update_proj_gap),
                    "scale": scale,
                    "scale_type": scale_type,
                    "proj": str(args.apollo_proj),
                    "proj_type": str(args.apollo_proj_type),
                }
            ],
            lr=args.lr,
            betas=(0.9, 0.999),
            eps=1e-6,
            weight_decay=args.weight_decay,
            correct_bias=True,
            scale_front=scale_front,
            disable_nl=bool(args.apollo_disable_nl),
            seed=int(args.apollo_seed),
            state_dtype=args.apollo_state_dtype,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed),
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)
    if opt_lower == "scale":
        main_opt = ScaleOptimizer(
            hid_list,
            lr=args.lr,
            weight_decay=args.weight_decay,
            wd_in_fp32=True,
            stochastic_rounding=True,
            sr_seed=int(args.seed),
        )
        return MultiOpt(main_opt, vocab_opt, aux_opt, main=main_opt, vocab=vocab_opt, aux=aux_opt)

    raise ValueError(f"Optimizer {args.optimizer} not supported")


@torch.no_grad()
def evaluate_pretokenized(model, val_arr, max_length, eval_tokens, batch_size, global_rank, world_size, device, chunked_ce: bool = True):
    """Deterministic contiguous validation over strictly disjoint val_arr."""
    was_training = model.training
    model.eval()

    n_seqs_avail = len(val_arr) // max_length
    n_seqs_target = max(1, eval_tokens // max_length)
    n_seqs = min(n_seqs_avail, n_seqs_target)

    rank_seq_indices = list(range(global_rank, n_seqs, world_size))
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    seq_count = torch.zeros((), device=device, dtype=torch.float64)

    for start in range(0, len(rank_seq_indices), batch_size):
        chunk = rank_seq_indices[start : start + batch_size]
        x_np = np.stack([val_arr[idx * max_length : (idx + 1) * max_length] for idx in chunk]).astype(np.int64)
        input_ids = torch.from_numpy(x_np).to(device, non_blocking=True)
        attention_mask = torch.ones_like(input_ids)
        labels = input_ids.clone()
        if chunked_ce:
            loss = forward_causal_lm_chunked_ce(model, input_ids, attention_mask, labels)
        else:
            loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
        cur_bs = len(chunk)
        loss_sum += loss.detach().to(torch.float64) * cur_bs
        seq_count += cur_bs

    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(seq_count, op=dist.ReduceOp.SUM)

    total_seqs = max(float(seq_count.item()), 1.0)
    mean_loss = float((loss_sum / total_seqs).item())
    perplexity = math.exp(min(mean_loss, 50.0))
    evaluated_tokens = int(total_seqs * max_length)

    if was_training:
        model.train()
    return mean_loss, perplexity, evaluated_tokens


@torch.no_grad()
def evaluate_model(model, preprocess_batched, pad_idx, global_rank, world_size, device, batch_size, single_gpu=False):
    import datasets.distributed

    _time = time.time()
    val_data = load_local_data(split='validation', max_samples=10000, seed=42)
    logger.info(f"Loaded validation dataset in {time.time() - _time:.2f} seconds")

    if not single_gpu and world_size > 1:
        val_data = datasets.distributed.split_dataset_by_node(val_data, rank=global_rank, world_size=world_size)

    val_data_mapped = val_data.map(
        preprocess_batched,
        batched=True,
        remove_columns=["text", "timestamp", "url"],
        load_from_cache_file=True
    )
    val_data_mapped.batch = lambda bs: training_utils.batch_fn(val_data_mapped, bs)

    target_eval_tokens = 10_000_000
    evaluated_on_tokens = 0
    total_loss = torch.tensor(0.0).to(device)
    total_batches = 0
    logger.info(f"Eval set prepared in {time.time() - _time:.2f} seconds")

    was_training = model.training
    model.eval()
    for batch in val_data_mapped.batch(batch_size=batch_size):
        if evaluated_on_tokens > target_eval_tokens:
            break
        total_batches += 1

        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        labels[labels == pad_idx] = -100
        loss = model(**batch, labels=labels).loss
        total_loss += loss.detach()

        evaluated_on_tokens += (batch["input_ids"] != pad_idx).sum().item() * world_size

    total_loss = total_loss / max(total_batches, 1)

    if world_size > 1 and dist.is_initialized():
        gathered_losses = [torch.zeros_like(total_loss) for _ in range(world_size)]
        dist.all_gather(gathered_losses, total_loss)
        mean_loss = sum([t.item() for t in gathered_losses]) / world_size
    else:
        mean_loss = float(total_loss.item())

    perplexity = math.exp(min(mean_loss, 50.0))
    if was_training:
        model.train()
    return mean_loss, perplexity, evaluated_on_tokens


def main(args):
    wall_start = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    use_ddp = (not args.single_gpu) and ("LOCAL_RANK" in os.environ)
    if use_ddp:
        global_rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", rank=global_rank, world_size=world_size)
        device = f"cuda:{local_rank}"
        logger.info(f"Process group initialized (rank={global_rank}/{world_size}, local={local_rank})")
    elif args.single_gpu:
        global_rank = 0
        local_rank = 0
        world_size = 1
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
            device = "cuda:0"
        else:
            device = "cpu"
        logger.info(f"Running in single_gpu mode on {device} (no dist process group)")
    else:
        assert "LOCAL_RANK" in os.environ, "torchrun should set LOCAL_RANK (or pass --single_gpu)"
        raise RuntimeError("Unreachable")

    if args.total_batch_size is not None:
        if args.gradient_accumulation is None:
            assert args.total_batch_size % world_size == 0, "total_batch_size must be divisible by world_size"
            args.gradient_accumulation = args.total_batch_size // (args.batch_size * world_size)
            assert args.gradient_accumulation > 0, "gradient_accumulation must be greater than 0"

    assert args.gradient_accumulation * args.batch_size * world_size == args.total_batch_size, (
        "gradient_accumulation * batch_size * world_size must be equal to total_batch_size"
    )

    if global_rank != 0:
        logger.remove()

    logger.info(f"Using rank {global_rank}/{world_size} (only rank 0 will log)")
    logger.info("*" * 40)
    for k, v in vars(args).items():
        logger.info(f"{k:30} {v}")
    logger.info("*" * 40)

    ###########################
    # Load config & data
    ###########################
    model_config = AutoConfig.from_pretrained(args.model_config)
    bin_dtype_str = str(getattr(args, "bin_dtype", "auto")).lower()
    if bin_dtype_str == "uint32" or (bin_dtype_str == "auto" and getattr(model_config, "vocab_size", 0) > 65535):
        bin_np_dtype = np.uint32
    else:
        bin_np_dtype = np.uint16

    val_arr = None
    preprocess_batched = None
    if args.pretokenized_bin is not None:
        if getattr(args, "pretokenized_val_bin", None) is not None:
            train_arr = np.memmap(args.pretokenized_bin, dtype=bin_np_dtype, mode="r")
            val_arr = np.memmap(args.pretokenized_val_bin, dtype=bin_np_dtype, mode="r")
            assert len(train_arr) > args.max_length + 1, (
                f"pretokenized_bin length {len(train_arr)} must exceed max_length + 1"
            )
            assert len(val_arr) >= args.max_length, (
                f"pretokenized_val_bin length {len(val_arr)} must be >= max_length"
            )
        else:
            arr = np.memmap(args.pretokenized_bin, dtype=bin_np_dtype, mode="r")
            assert len(arr) > args.val_tokens + args.max_length + 1, (
                f"pretokenized_bin length {len(arr)} must exceed val_tokens ({args.val_tokens}) + max_length + 1"
            )
            train_arr = arr[:-args.val_tokens]
            val_arr = arr[-args.val_tokens:]
        dataloader = PretokenizedBatchIterator(
            train_arr,
            batch_size=args.batch_size,
            max_length=args.max_length,
            seed=args.seed + 1000 + global_rank,
        )
        pad_idx = -100
        dataset_name = os.path.basename(os.path.dirname(os.path.abspath(args.pretokenized_bin)))
        logger.info(
            f"Loaded pretokenized memmap {args.pretokenized_bin} ({bin_np_dtype.__name__}): "
            f"train={len(train_arr):,} tok, val={len(val_arr):,} tok (disjoint)"
        )
    else:
        import datasets
        import datasets.distributed
        from peft_pretraining.dataloader import PreprocessedIterableDataset

        samples_needed = int(args.num_training_steps * args.total_batch_size * 1.2)
        logger.info(f"Auto-calculated samples needed: {samples_needed} based on {args.num_training_steps} steps")
        local_data = load_local_data(split='train', max_samples=samples_needed, seed=args.seed)
        if local_data is not None:
            data = local_data
        else:
            logger.info("Using original streaming approach")
            data = datasets.load_dataset("allenai/c4", "en", split="train", streaming=True)
            data = data.shuffle(seed=args.seed)

        if not args.single_gpu and world_size > 1:
            data = datasets.distributed.split_dataset_by_node(
                data, rank=global_rank, world_size=world_size,
            )

        tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base", model_max_length=args.max_length)

        def preprocess_batched(batch):
            return tokenizer(
                batch["text"],
                max_length=args.max_length,
                truncation=True,
                padding="max_length",
                return_tensors="pt",
            )

        dataset = PreprocessedIterableDataset(data, tokenizer, batch_size=args.batch_size, max_length=args.max_length)
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=args.workers)
        pad_idx = tokenizer.pad_token_id
        dataset_name = "c4"

    if args.use_hf_model:
        base_model: HF_LlamaForCausalLM = AutoModelForCausalLM.from_config(model_config)
    else:
        base_model = LlamaForCausalLM(model_config)

    if args.activation_checkpointing:
        base_model.gradient_checkpointing_enable()

    global_step = 0
    update_step = 0
    tokens_seen = 0
    tokens_seen_before = 0

    # Setup POET config and wrap model (lazy third_party/poet import)
    poet_config = None
    POETModel = None
    get_poet_params = None
    opt_lower = args.optimizer.lower()
    if opt_lower in ("poet", "q_poet"):
        POETConfig, QPOETConfig, POETModel, _, _, _, _, get_poet_params = _import_poet()
    if opt_lower == "poet":
        poet_config = POETConfig(
            block_size=args.poet_block_size,
            merge_interval=args.poet_merge_interval,
            poet_lr=args.poet_lr,
            base_lr=args.lr,
            weight_decay=args.weight_decay,
            mem_efficient_mode=args.poet_mem_efficient_mode,
        )
        logger.info("Using POET optimizer")
    elif opt_lower == "q_poet":
        poet_config = QPOETConfig(
            block_size=args.poet_block_size,
            merge_interval=args.poet_merge_interval,
            poet_lr=args.poet_lr,
            base_lr=args.lr,
            weight_decay=args.weight_decay,
            weight_bits=args.weight_bits,
            weight_group_size=args.weight_group_size,
        )
        logger.info("Using QPOET optimizer (INT8 quantization)")

    if poet_config is not None:
        model = POETModel(base_model, poet_config)
    else:
        model = base_model

    if args.continue_from is not None:
        logger.info(f"Loading model from {args.continue_from}")
        checkpoint_path = os.path.join(args.continue_from, "pytorch_model.bin")
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"), strict=True)
        if os.path.exists(os.path.join(args.continue_from, "training_state.json")):
            with open(os.path.join(args.continue_from, "training_state.json")) as f:
                _old_state = json.load(f)
            global_step = _old_state["global_step"]
            update_step = _old_state["update_step"]
            tokens_seen = _old_state["tokens_seen"]
            tokens_seen_before = _old_state["tokens_seen_before"]

    if args.dtype in ["bf16", "bfloat16"]:
        model = model.to(device=device, dtype=torch.bfloat16)
    else:
        model = model.to(device=device)

    # Preserve unwrapped references BEFORE torch.compile and DDP
    poet_model_ref = model if (POETModel is not None and isinstance(model, POETModel)) else None
    raw_model_ref = model.base_model if poet_model_ref is not None else model
    base_model_for_save = raw_model_ref

    n_total_params = sum(p.numel() for p in model.parameters())
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    hidden_2d_named = _get_hidden_2d_linear_modules(raw_model_ref)
    hidden_2d_params = [m.weight for _, m in hidden_2d_named]
    poet_params_list = get_poet_params(model) if poet_model_ref is not None else []

    run_config = dict(vars(args))
    run_config.update({
        "max_lr": run_config.pop("lr"),
        "total_params_M": n_total_params / 1_000_000,
        "dataset": dataset_name,
        "model": model_config.to_dict(),
        "world_size": world_size,
        "device": str(device),
    })

    vocab_all = vocab_2d_params(raw_model_ref, hidden_2d_named, include_frozen=True)

    # Setup optimizer
    optimizer = build_optimizer(
        model=model,
        poet_config=poet_config,
        hidden_2d_params=hidden_2d_params,
        trainable_params=trainable_params,
        args=args,
        hidden_2d_named=hidden_2d_named,
        raw_model_ref=raw_model_ref,
    )

    scheduler = training_utils.get_scheduler(
        optimizer=optimizer,
        scheduler_type=args.scheduler,
        num_training_steps=args.num_training_steps,
        warmup_steps=args.warmup_steps,
        min_lr_ratio=args.min_lr_ratio,
        num_stable_steps=args.num_stable_steps,
    )

    # Step-0 SVD probes before compile / DDP
    step0_svd_summary = {}
    step0_sv_map = None
    if global_rank == 0:
        step0_svd_summary, step0_sv_map = compute_svd_probes(raw_model_ref, device)

    if not args.no_compile:
        torch.compiler.reset()
        model = torch.compile(model)

    if use_ddp:
        if any(k in opt_lower for k in ("poet", "muon", "muon8bit", "adamw", "adamw8bit", "subpolar", "galore", "galore2", "apollo", "fira", "scale")):
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                broadcast_buffers=False,
            )
            if global_rank != 0:
                base_model_for_save = None
        else:
            mixed_precision_policy = None
            if args.dtype in ["bf16", "bfloat16"]:
                mixed_precision_policy = MixedPrecision(
                    param_dtype=torch.bfloat16,
                    reduce_dtype=torch.bfloat16,
                    buffer_dtype=torch.bfloat16,
                )
            gpus_per_node = torch.cuda.device_count()
            device_mesh = init_device_mesh(
                "cuda",
                (world_size // gpus_per_node, gpus_per_node),
                mesh_dim_names=("replicate", "shard"),
            )
            model = FSDP(
                model,
                device_id=local_rank,
                mixed_precision=mixed_precision_policy,
                sharding_strategy=ShardingStrategy.HYBRID_SHARD,
                device_mesh=device_mesh,
                use_orig_params=True,
            )

    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)

    metrics_file = None
    if global_rank == 0 and args.metrics_jsonl is not None:
        Path(args.metrics_jsonl).parent.mkdir(parents=True, exist_ok=True)
        metrics_file = open(args.metrics_jsonl, "w", encoding="utf-8")

    def run_eval():
        if args.pretokenized_bin is not None:
            return evaluate_pretokenized(
                model, val_arr, args.max_length, args.eval_tokens, args.batch_size, global_rank, world_size, device,
                chunked_ce=bool(getattr(args, "chunked_ce", 1)) and (poet_model_ref is None) and (not use_ddp),
            )
        return evaluate_model(
            model, preprocess_batched, pad_idx, global_rank, world_size, device, args.batch_size, single_gpu=args.single_gpu
        )

    step0_val_loss = None
    step0_val_ppl = None
    best_val_loss = float("inf")
    best_val_ppl = float("inf")
    final_val_loss = None
    final_val_ppl = None

    if args.eval_at_step0:
        val_loss0, val_ppl0, eval_tok0 = run_eval()
        step0_val_loss = val_loss0
        step0_val_ppl = val_ppl0
        best_val_loss = val_loss0
        best_val_ppl = val_ppl0
        final_val_loss = val_loss0
        final_val_ppl = val_ppl0
        if global_rank == 0:
            logger.info(f"Step-0 eval loss: {val_loss0:.6f}, perplexity: {val_ppl0:.3f}, evaluated tokens: {eval_tok0}")
            if metrics_file is not None:
                metrics_file.write(json.dumps({
                    "step": 0,
                    "val_loss": val_loss0,
                    "val_ppl": val_ppl0,
                    "eval_tokens": eval_tok0,
                }) + "\n")
                metrics_file.flush()

    if global_rank == 0:
        pbar = tqdm(total=args.num_training_steps - update_step, desc="Update steps", ncols=80)

    update_time = time.perf_counter()
    local_step = 0
    optimizer_step_count = 0
    accum_loss = 0.0
    last_train_loss = None
    total_train_time = 0.0
    steady_train_time = 0.0
    steady_tokens_seen = 0
    logged_overlaps = []
    logged_overlaps_post1 = []
    logged_update_rms = []
    logged_h_perp = []
    total_grad_norm = None

    for batch_idx, batch in enumerate(dataloader):
        if update_step >= args.num_training_steps:
            logger.info(f"Reached max number of update steps ({args.num_training_steps}). Stopping training.")
            break

        global_step += 1
        local_step += 1

        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        labels = batch["input_ids"].clone()
        if pad_idx is not None and pad_idx >= 0:
            labels[labels == pad_idx] = -100
            tokens_seen += (batch["input_ids"] != pad_idx).sum().item() * world_size
        else:
            tokens_seen += batch["input_ids"].numel() * world_size

        is_accumulating = (global_step % args.gradient_accumulation) != 0
        use_chunked = bool(getattr(args, "chunked_ce", 1)) and (poet_model_ref is None) and (not use_ddp)
        if use_ddp and is_accumulating:
            with model.no_sync():
                loss = model(**batch, labels=labels).loss
                scaled_loss = loss / args.gradient_accumulation
                scaled_loss.backward()
        else:
            loss = (
                forward_causal_lm_chunked_ce(model, batch["input_ids"], batch.get("attention_mask"), labels)
                if use_chunked
                else model(**batch, labels=labels).loss
            )
            scaled_loss = loss / args.gradient_accumulation
            scaled_loss.backward()
        accum_loss += float(loss.detach().item()) / float(args.gradient_accumulation)

        if is_accumulating:
            continue

        # Update step
        if args.grad_clipping != 0.0:
            if "poet" in opt_lower:
                _, _, _, _, _, _, calc_poet_grad_clipping_value, _ = _import_poet()
                parameters = []
                for group in optimizer.param_groups:
                    parameters.extend(group["params"])
                current_grad_clipping_value = calc_poet_grad_clipping_value(
                    global_step=optimizer_step_count,
                    grad_clipping=args.grad_clipping,
                    warmup_steps=10,
                    poet_merge_interval=args.poet_merge_interval,
                    min_ratio=0.1,
                    max_steps=args.gd_warmup_steps,
                )
                total_grad_norm = torch.nn.utils.clip_grad_norm_(parameters, current_grad_clipping_value)
            elif opt_lower in ("muon", "muon8bit", "adamw", "adamw8bit", "subpolar", "galore", "galore2", "apollo", "apollo_mini", "fira", "scale") or args.single_gpu:
                total_grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clipping)
            else:
                total_grad_norm = FSDP.clip_grad_norm_(model, args.grad_clipping)

        next_update_step = update_step + 1
        do_eval = (args.eval_every > 0) and (next_update_step % args.eval_every == 0)
        do_log = (next_update_step == 1) or (args.log_every > 0 and next_update_step % args.log_every == 0) or do_eval or (next_update_step == args.num_training_steps)

        if hasattr(optimizer, "track_stats"):
            optimizer.track_stats = do_log

        if global_rank == 0:
            pbar.update(1)

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_step_count += 1

        if poet_model_ref is not None:
            poet_model_ref.merge_if_needed(optimizer_step_count)

        update_step = next_update_step
        if str(device).startswith("cuda") and do_log:
            torch.cuda.synchronize(device)
        step_dt = max(time.perf_counter() - update_time, 1e-9)
        total_train_time += step_dt

        # Save checkpoint if enabled
        if (not args.no_save_checkpoint) and local_step > args.gradient_accumulation and update_step % args.save_every == 0:
            current_model_directory = f"{args.save_dir}/model_{update_step}"
            logger.info(f"Saving model and optimizer to {current_model_directory}, update step {update_step}")
            os.makedirs(args.save_dir, exist_ok=True)
            if any(k in opt_lower for k in ("poet", "muon", "muon8bit", "adamw", "adamw8bit", "subpolar", "galore", "galore2", "apollo", "fira", "scale")):
                if global_rank == 0:
                    base_model_for_save.save_pretrained(current_model_directory, max_shard_size="100GB")
            else:
                if use_ddp:
                    with FSDP.state_dict_type(
                        model, StateDictType.FULL_STATE_DICT,
                        FullStateDictConfig(offload_to_cpu=True, rank0_only=True),
                    ):
                        full_state_dict = model.state_dict()
                    if global_rank == 0:
                        base_model_for_save.save_pretrained(current_model_directory, state_dict=full_state_dict)
                else:
                    base_model_for_save.save_pretrained(current_model_directory)
            if global_rank == 0:
                torch.save({
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "update_step": update_step,
                    "global_step": global_step,
                    "config": run_config,
                    "dtype": args.dtype,
                }, f"{current_model_directory}/optimizer.pt")

        val_rec = {}
        if do_eval:
            logger.info(f"Performing evaluation at step {update_step}")
            eval_loss, eval_ppl, evaluated_on_tokens = run_eval()
            final_val_loss = eval_loss
            final_val_ppl = eval_ppl
            if eval_loss < best_val_loss:
                best_val_loss = eval_loss
                best_val_ppl = eval_ppl
            val_rec = {
                "val_loss": eval_loss,
                "val_ppl": eval_ppl,
                "eval_tokens": evaluated_on_tokens,
            }
            logger.info(
                f"Eval loss at step: {update_step}, loss: {eval_loss:.6f}, "
                f"perplexity: {eval_ppl:.3f}, evaluated tokens: {evaluated_on_tokens}"
            )

        lr = next(
            (g["lr"] for g in optimizer.param_groups if g.get("use_subpolar") or ("rank" in g)),
            optimizer.param_groups[0]["lr"],
        )
        tokens_in_update = tokens_seen - tokens_seen_before
        tokens_seen_before = tokens_seen
        tok_per_sec = tokens_in_update / step_dt
        last_train_loss = accum_loss
        if update_step > 1:
            steady_train_time += step_dt
            steady_tokens_seen += tokens_in_update

        if global_rank == 0 and do_log:
            rec = {
                "step": update_step,
                "global_step": global_step,
                "train_loss": accum_loss,
                "lr": lr,
                "tokens_seen": tokens_seen,
                "tok_per_sec": tok_per_sec,
            }
            if total_grad_norm is not None:
                rec["grad_norm"] = float(total_grad_norm.item()) if isinstance(total_grad_norm, torch.Tensor) else float(total_grad_norm)
            if hasattr(optimizer, "last_stats") and isinstance(optimizer.last_stats, dict):
                rec.update(optimizer.last_stats)
                if "mean_grassmann_overlap" in optimizer.last_stats:
                    ov_val = float(optimizer.last_stats["mean_grassmann_overlap"])
                    logged_overlaps.append(ov_val)
                    if update_step >= 2:
                        logged_overlaps_post1.append(ov_val)
                if "mean_update_rms" in optimizer.last_stats:
                    logged_update_rms.append(float(optimizer.last_stats["mean_update_rms"]))
                if "mean_h_perp" in optimizer.last_stats:
                    logged_h_perp.append(float(optimizer.last_stats["mean_h_perp"]))
            rec.update(val_rec)
            if metrics_file is not None:
                metrics_file.write(json.dumps(rec) + "\n")
                metrics_file.flush()

            extra = ""
            if "val_loss" in val_rec:
                extra += f", val_loss: {val_rec['val_loss']:.4f}, val_ppl: {val_rec['val_ppl']:.2f}"
            if "mean_grassmann_overlap" in rec:
                extra += f", ov: {rec['mean_grassmann_overlap']:.4f}"
            logger.info(
                f"Update step {update_step}/{args.num_training_steps}, loss: {accum_loss:.4f}, "
                f"lr: {lr:.2e}, tokens: {tokens_seen:,}, tok/s: {tok_per_sec:,.0f}{extra}"
            )

        accum_loss = 0.0
        update_time = time.perf_counter()

    # END of training loop
    logger.info("Training finished")
    if global_rank == 0:
        pbar.close()

    # Capture optimizer state memory & SVD probes BEFORE releasing optimizer/model
    state_mem = compute_state_memory_stats(optimizer, args.optimizer, hidden_2d_params, poet_params_list, vocab_params=vocab_all)
    final_svd_summary = {}
    if global_rank == 0:
        final_svd_summary, _ = compute_svd_probes(raw_model_ref, device, ref_singular_values=step0_sv_map)

    if not args.no_save_checkpoint:
        current_model_directory = f"{args.save_dir}/model_{update_step}"
        if not os.path.exists(current_model_directory):
            os.makedirs(args.save_dir, exist_ok=True)
            if any(k in opt_lower for k in ("poet", "muon", "muon8bit", "adamw", "adamw8bit", "subpolar", "galore", "galore2", "apollo", "fira", "scale")):
                if global_rank == 0:
                    base_model_for_save.save_pretrained(current_model_directory)
            if global_rank == 0:
                torch.save({
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "update_step": update_step,
                    "global_step": global_step,
                    "config": run_config,
                    "dtype": args.dtype,
                }, f"{current_model_directory}/optimizer.pt")

    # Final evaluation (skip duplicate if last step already evaluated)
    if final_val_loss is None or (args.eval_every <= 0) or (update_step % args.eval_every != 0):
        logger.info("Running final evaluation")
        eval_loss, eval_ppl, evaluated_on_tokens = run_eval()
        final_val_loss = eval_loss
        final_val_ppl = eval_ppl
        if eval_loss < best_val_loss:
            best_val_loss = eval_loss
            best_val_ppl = eval_ppl
        if global_rank == 0:
            logger.info(f"Final eval loss: {eval_loss:.6f}, perplexity: {eval_ppl:.3f}, evaluated tokens: {evaluated_on_tokens}")
            if metrics_file is not None:
                metrics_file.write(json.dumps({
                    "step": update_step,
                    "val_loss": eval_loss,
                    "val_ppl": eval_ppl,
                    "eval_tokens": evaluated_on_tokens,
                    "is_final": True,
                }) + "\n")
                metrics_file.flush()

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2)
        if str(device).startswith("cuda")
        else 0.0
    )
    peak_mem_gb = (
        round(torch.cuda.max_memory_allocated(device) / 1e9, 4)
        if str(device).startswith("cuda")
        else 0.0
    )

    if metrics_file is not None:
        metrics_file.close()

    if global_rank == 0 and args.summary_json is not None:
        Path(args.summary_json).parent.mkdir(parents=True, exist_ok=True)
        avg_tps = round(tokens_seen / max(total_train_time, 1e-9), 1)
        steady_tps = (
            round(steady_tokens_seen / max(steady_train_time, 1e-9), 1)
            if steady_tokens_seen > 0
            else avg_tps
        )
        ov_series = logged_overlaps_post1 if logged_overlaps_post1 else logged_overlaps
        mean_ov = round(sum(ov_series) / len(ov_series), 6) if ov_series else None
        mean_urms = round(sum(logged_update_rms) / len(logged_update_rms), 6) if logged_update_rms else None
        mean_hp = round(sum(logged_h_perp) / len(logged_h_perp), 6) if logged_h_perp else None
        summary = {
            "optimizer": args.optimizer,
            "model_config": args.model_config,
            "num_params": n_total_params,
            "num_hidden_2d_params": len(hidden_2d_params),
            "update_steps": update_step,
            "tokens_seen": tokens_seen,
            "tok_per_sec": avg_tps,
            "avg_tok_per_sec": avg_tps,
            "steady_tok_per_sec": steady_tps,
            "train_time_sec": round(total_train_time, 2),
            "wall_time_sec": round(time.perf_counter() - wall_start, 2),
            "peak_vram_mb": peak_vram_mb,
            "peak_mem_gb": peak_mem_gb,
            "final_train_loss": round(last_train_loss, 6) if last_train_loss is not None else None,
            "step0_val_loss": round(step0_val_loss, 6) if step0_val_loss is not None else None,
            "step0_val_ppl": round(step0_val_ppl, 4) if step0_val_ppl is not None else None,
            "best_val_loss": round(best_val_loss, 6) if best_val_loss < float("inf") else None,
            "best_val_ppl": round(best_val_ppl, 4) if best_val_ppl < float("inf") else None,
            "final_val_loss": round(final_val_loss, 6) if final_val_loss is not None else None,
            "final_val_ppl": round(final_val_ppl, 4) if final_val_ppl is not None else None,
            "mean_grassmann_overlap": mean_ov,
            "mean_update_rms": mean_urms,
            "mean_h_perp": mean_hp,
            "step0_svd_probes": step0_svd_summary,
            "final_svd_probes": final_svd_summary,
            "config": vars(args),
        }
        summary.update(state_mem)
        Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        logger.info(f"Summary written to {args.summary_json}")

    if use_ddp and dist.is_initialized():
        dist.destroy_process_group()

    logger.info("Script finished successfully")


if __name__ == "__main__":
    print("Starting script")
    args = parse_args(None)
    main(args)
