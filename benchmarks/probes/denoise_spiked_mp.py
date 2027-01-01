#!/usr/bin/env python3
"""Pure-CPU bi-diagonal ULP tail-calibrated Spiked-MP trajectory rank denoiser.

Implements rank-preserving bi-diagonal ULP noise standardization:
  dW_tilde = D_r^{-1} (W_T - alpha_T * W_0) D_c^{-1}
with positive diagonal factors D_r, D_c computed strictly from frozen W_0,
followed by analytical Marchenko-Pastur tail calibration at rank fraction
tau = floor(tail_frac * d_min) and conservative 1.15x signal-mode counting.

Usage:
  CUDA_VISIBLE_DEVICES="" python benchmarks/probes/denoise_spiked_mp.py \
    --base_dir /path/to/Qwen3-8B-Base \
    --ckpt lora_r64=/path/to/ckpt_lora64 \
    --ckpt subpolar_r8=/path/to/ckpt_r8 \
    --layers 0,18,35 --tail_frac 0.75 --threads 8 \
    --out ./runs/systems/probes/spiked_mp_denoised.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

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

_KAPPA_CACHE: Dict[Tuple[int, int, int], Tuple[float, float]] = {}


def mp_cdf(lam: float, gamma: float, n_quad: int = 2048) -> float:
    """Exact Marchenko-Pastur CDF F_{MP,gamma}(lam)."""
    l_minus = (1.0 - math.sqrt(gamma)) ** 2
    l_plus = (1.0 + math.sqrt(gamma)) ** 2
    if lam <= l_minus:
        return 0.0
    if lam >= l_plus:
        return 1.0
    c = 0.5 * (l_plus + l_minus)
    r = 0.5 * (l_plus - l_minus)
    cos_t = max(-1.0, min(1.0, (c - lam) / r))
    theta_max = math.acos(cos_t)
    if gamma >= 1.0 - 1e-12:
        return max(0.0, min(1.0, (theta_max + math.sin(theta_max)) / math.pi))
    edges = np.linspace(0.0, theta_max, n_quad + 1)
    thetas = 0.5 * (edges[:-1] + edges[1:])
    dt = theta_max / n_quad
    xs = c - r * np.cos(thetas)
    integrand = (r * r * np.sin(thetas) ** 2) / (2.0 * math.pi * gamma * xs)
    return max(0.0, min(1.0, float(np.sum(integrand) * dt)))


def mp_kappa(d_min: int, d_max: int, k_tail: int) -> Tuple[float, float]:
    """Return (kappa_MP, q_tau) where kappa_MP = (1 + sqrt(gamma)) / q_tau."""
    key = (d_min, d_max, k_tail)
    if key in _KAPPA_CACHE:
        return _KAPPA_CACHE[key]
    gamma = d_min / float(d_max)
    tau = (k_tail - 0.5) / float(d_min)
    target_cdf = max(1e-6, min(1.0 - 1e-6, 1.0 - tau))
    lo = (1.0 - math.sqrt(gamma)) ** 2
    hi = (1.0 + math.sqrt(gamma)) ** 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mp_cdf(mid, gamma) < target_cdf:
            lo = mid
        else:
            hi = mid
    q_tau = math.sqrt(0.5 * (lo + hi))
    kappa = (1.0 + math.sqrt(gamma)) / max(q_tau, 1e-12)
    _KAPPA_CACHE[key] = (kappa, q_tau)
    return kappa, q_tau


def bf16_ulp_fp32(w: torch.Tensor) -> torch.Tensor:
    abs_w = w.bfloat16().float().abs().clamp_min(2.0 ** -126)
    return torch.pow(2.0, torch.floor(torch.log2(abs_w)) - 7.0)


def compute_mp_1step(w_ref_fp32: torch.Tensor) -> Dict[str, float]:
    d_min, d_max = min(w_ref_fp32.shape), max(w_ref_fp32.shape)
    ulp_rms = float(bf16_ulp_fp32(w_ref_fp32).square().mean().sqrt().item())
    edge = math.sqrt(d_min) + math.sqrt(d_max)
    return {
        "ulp_rms": ulp_rms,
        "sigma_mp_rtn_1": edge * ulp_rms / math.sqrt(12.0),
        "sigma_mp_sr_1": edge * ulp_rms / math.sqrt(6.0),
    }


def bi_diag_ulp_whiten(dw: torch.Tensor, w_ref: torch.Tensor) -> torch.Tensor:
    """Rank-preserving bi-diagonal ULP whitening D_r^{-1} dW D_c^{-1}."""
    ulp = bf16_ulp_fp32(w_ref)
    ur = ulp.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-30)
    uc = (ulp / ur).square().mean(dim=0, keepdim=True).sqrt().clamp_min(1e-30)
    return (dw / ur) / uc


def erank_from_sv(s: np.ndarray) -> float:
    s = np.maximum(s, 0.0)
    tot = float(s.sum())
    if tot <= 1e-30:
        return 0.0
    p = s / tot
    nz = p > 1e-15
    return float(math.exp(-float(np.sum(p[nz] * np.log(p[nz])))))


def analyze_full_sv_spiked_mp(
    sv_t: torch.Tensor,
    shape: Tuple[int, int],
    w_ref_fp32: Optional[torch.Tensor] = None,
    tail_frac: float = 0.75,
) -> Dict[str, Any]:
    """Compute tail-calibrated T-step Spiked-MP denoised spectral metrics."""
    sv = np.maximum(sv_t.detach().cpu().numpy().astype(np.float64), 0.0)
    d_min, d_max = min(shape), max(shape)
    if len(sv) != d_min:
        raise ValueError(f"Expected {d_min} singular values, got {len(sv)}")

    k_tail = max(1, min(d_min, int(math.floor(tail_frac * d_min))))
    kappa_75, _ = mp_kappa(d_min, d_max, k_tail)
    sigma_tail = float(sv[k_tail - 1])
    sigma_mp_hat = kappa_75 * sigma_tail

    sq = sv * sv
    den_sq = np.maximum(sq - sigma_mp_hat * sigma_mp_hat, 0.0)
    den_sv = np.sqrt(den_sq)

    s1 = float(sv[0]) if d_min > 0 else 0.0
    den_s1 = float(den_sv[0]) if d_min > 0 else 0.0
    r_sig_105 = int(np.sum(sv > 1.05 * sigma_mp_hat)) if sigma_mp_hat > 0 else int(np.sum(sv > 1e-7 * max(s1, 1e-12)))
    r_sig_115 = int(np.sum(sv > 1.15 * sigma_mp_hat)) if sigma_mp_hat > 0 else r_sig_105
    srank_den = float(den_sq.sum() / max(den_s1 * den_s1, 1e-30)) if den_s1 > 0 else 0.0
    erank_den = erank_from_sv(den_sv) if den_s1 > 0 else 0.0
    mp1 = compute_mp_1step(w_ref_fp32) if w_ref_fp32 is not None else {"sigma_mp_sr_1": 0.0, "sigma_mp_rtn_1": 0.0}

    return {
        "shape": [int(shape[0]), int(shape[1])],
        "d_min": d_min,
        "d_max": d_max,
        "k_tail": k_tail,
        "kappa_mp": round(kappa_75, 6),
        "sigma_mp_hat_T": round(sigma_mp_hat, 6),
        "sigma_mp_sr_1step": round(mp1["sigma_mp_sr_1"], 6),
        "spec": round(s1, 6),
        "frob_den": round(math.sqrt(max(float(den_sq.sum()), 0.0)), 6),
        "r_sig_105": r_sig_105,
        "r_sig_115": r_sig_115,
        "srank_den": round(srank_den, 4),
        "erank_den": round(erank_den, 4),
        "s_64_over_s_65": round(float(sv[63]) / max(float(sv[64]), 1e-30), 4) if d_min >= 65 else 0.0,
        "s_65_over_mp_hat": round(float(sv[64]) / max(sigma_mp_hat, 1e-30), 4) if (d_min >= 65 and sigma_mp_hat > 0) else 0.0,
        "top256_sv": [round(float(x), 6) for x in sv[: min(256, d_min)].tolist()],
    }


def aggregate_spiked(per_layer: Dict[str, Dict[str, Any]], subset_projs: Optional[tuple] = None) -> Dict[str, Any]:
    items = [v for k, v in per_layer.items() if subset_projs is None or any(k.endswith(p) for p in subset_projs)]
    n = max(1, len(items))
    out: Dict[str, Any] = {"n_matrices": len(items)}
    for sk in (
        "sigma_mp_hat_T",
        "spec",
        "frob_den",
        "r_sig_105",
        "r_sig_115",
        "srank_den",
        "erank_den",
        "s_64_over_s_65",
        "s_65_over_mp_hat",
    ):
        out[f"mean_{sk}"] = round(sum(float(x[sk]) for x in items) / n, 6)
    out["n_layers_r_sig_115_gt_64"] = int(sum(1 for x in items if x["r_sig_115"] > 64))
    return out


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


def main() -> None:
    ap = argparse.ArgumentParser(description="Bi-ULP tail-calibrated Spiked-MP denoising for checkpoint deltas.")
    ap.add_argument("--base_dir", required=True, help="Reference/base checkpoint directory containing safetensors.")
    ap.add_argument("--ckpt", action="append", required=True, help="Target checkpoint as label=path (repeatable).")
    ap.add_argument("--layers", default="0,18,35", help="Comma-separated transformer layer indices.")
    ap.add_argument("--alpha_T", type=float, default=1.0, help="Exact weight-decay survival factor.")
    ap.add_argument("--tail_frac", type=float, default=0.75, help="MP tail rank fraction (default: 0.75).")
    ap.add_argument("--threads", type=int, default=8, help="PyTorch CPU thread count.")
    ap.add_argument("--out", required=True, help="Output JSON path.")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    t0 = time.time()

    ref_map = load_canonical_tensors(Path(args.base_dir), layers)
    res: Dict[str, Any] = {
        "meta": {
            "base_dir": args.base_dir,
            "layers": layers,
            "alpha_T": args.alpha_T,
            "tail_frac": args.tail_frac,
            "threads": args.threads,
            "method": "bi_diag_ulp_whiten + tail_calibrated_spiked_mp",
        },
        "checkpoints": {},
    }

    for spec in args.ckpt:
        if "=" not in spec:
            raise ValueError(f"Expected label=path for --ckpt, got: {spec!r}")
        label, path_str = spec.split("=", 1)
        wt_map = load_canonical_tensors(Path(path_str), layers)
        per_layer_bi: Dict[str, Any] = {}
        per_layer_raw: Dict[str, Any] = {}
        for k in sorted(wt_map.keys()):
            w_ref = ref_map[k].float()
            dw = wt_map[k].float() - args.alpha_T * w_ref
            per_layer_raw[k] = analyze_full_sv_spiked_mp(
                torch.linalg.svdvals(dw), tuple(dw.shape), w_ref_fp32=w_ref, tail_frac=args.tail_frac
            )
            dw_bi = bi_diag_ulp_whiten(dw, w_ref)
            per_layer_bi[k] = analyze_full_sv_spiked_mp(
                torch.linalg.svdvals(dw_bi), tuple(dw_bi.shape), w_ref_fp32=w_ref, tail_frac=args.tail_frac
            )
        all21 = aggregate_spiked(per_layer_bi)
        res["checkpoints"][label] = {
            "ckpt_dir": path_str,
            "all21": all21,
            "canon9": aggregate_spiked(per_layer_bi, PROJS_3),
            "raw_all21": aggregate_spiked(per_layer_raw),
            "per_layer": per_layer_bi,
        }
        print(
            f"[denoise_mp] {label}: r_sig_115={all21['mean_r_sig_115']:.2f} "
            f"erank_den={all21['mean_erank_den']:.2f} gt64={all21['n_layers_r_sig_115_gt_64']}/21",
            flush=True,
        )

    res["meta"]["elapsed_s"] = round(time.time() - t0, 2)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")
    print(f"[denoise_mp] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
