#!/usr/bin/env python3
"""Trajectory singular-spectrum probe for base vs. trained causal LM checkpoints.

Computes exact FP32 singular values of cumulative weight displacement
dW = W_T - alpha_T * W_0 across canonical attention and MLP projections
({q, k, v, o, gate, up, down}_proj), reporting raw spectra, 1-step BF16 ULP
Marchenko-Pastur floors, and optional rank-preserving bi-diagonal ULP whitening.

Usage:
  CUDA_VISIBLE_DEVICES="" python benchmarks/probes/probe_trajectory_rank.py \
    --base_dir /path/to/Qwen3-8B-Base \
    --ckpt subpolar_r8=/path/to/ckpt_r8 \
    --ckpt lora_r64=/path/to/ckpt_lora64 \
    --layers 0,18,35 --alpha_T 1.0 --threads 8 \
    --out ./runs/systems/probes/trajectory_spectra.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from safetensors import safe_open

ENERGY_KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)
RATIO_KS = (8, 9, 16, 17, 32, 64, 65, 128, 256)
PROJS_7 = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
PROJS_3 = ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")


def bf16_ulp_fp32(w: torch.Tensor) -> torch.Tensor:
    abs_w = w.bfloat16().float().abs().clamp_min(2.0 ** -126)
    return torch.pow(2.0, torch.floor(torch.log2(abs_w)) - 7.0)


def compute_mp_floors(w_ref_fp32: torch.Tensor) -> Dict[str, float]:
    d_min, d_max = min(w_ref_fp32.shape), max(w_ref_fp32.shape)
    ulp_rms = float(bf16_ulp_fp32(w_ref_fp32).square().mean().sqrt().item())
    edge = math.sqrt(d_min) + math.sqrt(d_max)
    return {
        "ulp_rms": ulp_rms,
        "sigma_mp_rtn": edge * ulp_rms / math.sqrt(12.0),
        "sigma_mp_sr": edge * ulp_rms / math.sqrt(6.0),
    }


def bi_diag_ulp_whiten(dw: torch.Tensor, w_ref: torch.Tensor) -> torch.Tensor:
    """Rank-preserving bi-diagonal ULP whitening D_r^{-1} dW D_c^{-1}."""
    ulp = bf16_ulp_fp32(w_ref)
    ur = ulp.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-30)
    uc = (ulp / ur).square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-30)
    return (dw / ur) / uc


def truncated_erank(sv: torch.Tensor, k: int) -> float:
    s = sv[: min(k, sv.numel())].clamp_min(0.0)
    tot = float(s.sum().item())
    if tot <= 1e-30:
        return 0.0
    p = s / tot
    nz = p > 1e-15
    return float(math.exp(-float((p[nz] * p[nz].log()).sum().item())))


def analyze_matrix_sv(sv: torch.Tensor, d_min: int, mp: Dict[str, float]) -> Dict[str, Any]:
    sv = sv.clamp_min(0.0)
    s1 = float(sv[0].item()) if sv.numel() > 0 else 0.0
    sq = sv.square()
    tot_sq = float(sq.sum().item())
    top512_sq = float(sq[: min(512, sv.numel())].sum().item())
    cum_sq = torch.cumsum(sq, dim=0)
    er64 = truncated_erank(sv, 64)
    er128 = truncated_erank(sv, 128)
    er256 = truncated_erank(sv, 256)
    mp_sr = max(mp["sigma_mp_sr"], 1e-30)
    abv = sv[sv > 2.0 * mp_sr]
    return {
        "d_min": d_min,
        "frob": round(math.sqrt(max(tot_sq, 0.0)), 6),
        "spec": round(s1, 6),
        "srank": round(tot_sq / max(s1 * s1, 1e-30), 4),
        "srank_256": round(float(sq[: min(256, sv.numel())].sum().item()) / max(s1 * s1, 1e-30), 4),
        "erank_full_over_dmin": round(truncated_erank(sv, d_min) / max(1, d_min), 6),
        "erank_64": round(er64, 4),
        "erank_64_norm": round(er64 / min(64, d_min), 6),
        "erank_128": round(er128, 4),
        "erank_128_norm": round(er128 / min(128, d_min), 6),
        "erank_256": round(er256, 4),
        "erank_256_norm": round(er256 / min(256, d_min), 6),
        "n_modes_above_2x_mp_sr": int(abv.numel()),
        "erank_above_2x_mp_sr": round(truncated_erank(abv, int(abv.numel())), 4) if abv.numel() > 0 else 0.0,
        "sigma_mp_sr": round(mp["sigma_mp_sr"], 6),
        "sigma_mp_rtn": round(mp["sigma_mp_rtn"], 6),
        "energy_full": {
            f"E_{k}": round(float(cum_sq[min(k, sv.numel()) - 1].item()) / max(tot_sq, 1e-30), 6)
            for k in ENERGY_KS
        },
        "energy_top512": {
            f"E_{k}": round(float(cum_sq[min(k, sv.numel()) - 1].item()) / max(top512_sq, 1e-30), 6)
            for k in ENERGY_KS
        },
        "sv_over_s1": {
            f"s_{k}_over_s1": round(float(sv[k - 1].item()) / max(s1, 1e-30), 6) if k <= sv.numel() else 0.0
            for k in RATIO_KS
        },
        "sv_over_mp_sr": {
            f"s_{k}_over_mp": round(float(sv[k - 1].item()) / mp_sr, 4) if k <= sv.numel() else 0.0
            for k in RATIO_KS
        },
        "top256_sv": [round(float(x), 6) for x in sv[: min(256, sv.numel())].tolist()],
    }


def load_canonical_tensors(model_dir: Path, layers: List[int]) -> Dict[str, torch.Tensor]:
    wanted = {f"model.layers.{l}.{p}.weight" for l in layers for p in PROJS_7}
    out: Dict[str, torch.Tensor] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        with safe_open(str(sf), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k in wanted:
                    out[k[:-7]] = f.get_tensor(k).to(torch.bfloat16)
    if len(out) != len(wanted):
        raise FileNotFoundError(f"Missing canonical tensors in {model_dir}: found {len(out)}/{len(wanted)}")
    return out


def aggregate_layers(per_layer: Dict[str, Dict[str, Any]], subset_projs: Optional[tuple] = None) -> Dict[str, Any]:
    items = [v for k, v in per_layer.items() if subset_projs is None or any(k.endswith(p) for p in subset_projs)]
    n = max(1, len(items))
    agg: Dict[str, Any] = {"n_matrices": len(items)}
    for sk in (
        "erank_64_norm",
        "erank_128_norm",
        "erank_256_norm",
        "erank_full_over_dmin",
        "erank_64",
        "erank_256",
        "n_modes_above_2x_mp_sr",
        "erank_above_2x_mp_sr",
        "srank",
        "srank_256",
        "frob",
        "spec",
        "sigma_mp_sr",
    ):
        agg[f"mean_{sk}"] = round(sum(x[sk] for x in items) / n, 6)
    for mk in ("energy_full", "energy_top512", "sv_over_s1", "sv_over_mp_sr"):
        agg[mk] = {kk: round(sum(x[mk][kk] for x in items) / n, 6) for kk in items[0][mk]}
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure FP32 trajectory singular spectra W_T - alpha_T * W_0.")
    ap.add_argument("--base_dir", required=True, help="Reference/base checkpoint directory containing safetensors.")
    ap.add_argument(
        "--ckpt",
        action="append",
        required=True,
        help="Target checkpoint as label=path (repeatable).",
    )
    ap.add_argument("--layers", default="0,18,35", help="Comma-separated transformer layer indices.")
    ap.add_argument("--alpha_T", type=float, default=1.0, help="Exact weight-decay survival factor (1.0 when wd=0).")
    ap.add_argument("--bi_ulp", action="store_true", help="Apply rank-preserving bi-diagonal ULP whitening before SVD.")
    ap.add_argument("--threads", type=int, default=8, help="PyTorch CPU thread count.")
    ap.add_argument("--out", required=True, help="Output JSON path.")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    t0 = time.time()

    ref_map = load_canonical_tensors(Path(args.base_dir), layers)
    results: Dict[str, Any] = {
        "meta": {
            "base_dir": args.base_dir,
            "layers": layers,
            "alpha_T": args.alpha_T,
            "bi_ulp": bool(args.bi_ulp),
            "threads": args.threads,
        },
        "checkpoints": {},
    }

    for spec in args.ckpt:
        if "=" not in spec:
            raise ValueError(f"Expected label=path for --ckpt, got: {spec!r}")
        label, path_str = spec.split("=", 1)
        wt_map = load_canonical_tensors(Path(path_str), layers)
        per_layer: Dict[str, Any] = {}
        for k in sorted(wt_map.keys()):
            w_ref = ref_map[k].float()
            dw = wt_map[k].float() - args.alpha_T * w_ref
            if args.bi_ulp:
                dw = bi_diag_ulp_whiten(dw, w_ref)
            sv = torch.linalg.svdvals(dw)
            per_layer[k] = analyze_matrix_sv(sv, min(dw.shape), compute_mp_floors(w_ref))
        results["checkpoints"][label] = {
            "ckpt_dir": path_str,
            "all21": aggregate_layers(per_layer),
            "canon9": aggregate_layers(per_layer, PROJS_3),
            "per_layer": per_layer,
        }
        print(
            f"[probe_traj] {label}: mean_srank={results['checkpoints'][label]['all21']['mean_srank']:.2f} "
            f"abv2mp={results['checkpoints'][label]['all21']['mean_n_modes_above_2x_mp_sr']:.2f}",
            flush=True,
        )

    results["meta"]["elapsed_s"] = round(time.time() - t0, 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8", newline="\n")
    print(f"[probe_traj] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
