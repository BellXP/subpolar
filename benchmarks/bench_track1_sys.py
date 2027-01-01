#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Track 1 system benchmark (allow_tf32=False) with idle-GPU guardrail and matched *_wd32sr timing.

Part 1: 7B single-matrix (4096, 11008) BF16 persistent state MiB and peak allocated delta MiB.
Part 2: 56-matrix compact Transformer (d=512, FFN=1280) pure optimizer.step() wall-clock ms/step across repeats (5 warmup, 25 timed).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import os
import socket
import statistics
import subprocess
import sys
import time
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS_DIR)
for pth in (REPO, os.path.join(REPO, "third_party", "poet")):
    if pth not in sys.path:
        sys.path.insert(0, pth)

from subpolar.baselines import ApolloAdamW, GaLoreAdamW, MuonOptimized
from subpolar.optim import BF16SRAdamW, SubPolar
from poet_torch.optim import POETAdamW
from poet_torch.utils.model_utils import replace_linear_with_poet

DEV = torch.device("cuda")
MIB = 1024.0 * 1024.0


def _query_gpu_snapshot(gpu_idx: int) -> Dict[str, object]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            str(gpu_idx),
        ],
        text=True,
    ).strip()
    parts = [x.strip() for x in out.split(",")]
    return {
        "index": int(parts[0]),
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_total_mib": int(parts[3]),
        "utilization_gpu_pct": int(parts[4]),
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "-C", REPO, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _state_bytes(opt: torch.optim.Optimizer, params: List[torch.Tensor]) -> int:
    total = 0
    for p in params:
        st = opt.state.get(p)
        if not isinstance(st, dict):
            continue
        for v in st.values():
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


def _measure_7b_step(
    build_fn: Callable[[], Tuple[torch.optim.Optimizer, List[torch.Tensor], int]],
    warmup_steps: int = 1,
) -> Dict[str, float]:
    _clear_cuda()
    opt, tracked_params, extra_param_bytes = build_fn()
    for _ in range(warmup_steps):
        opt.step()
    torch.cuda.synchronize()

    state_bytes = _state_bytes(opt, tracked_params) + extra_param_bytes
    base_alloc = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    opt.step()
    torch.cuda.synchronize()
    peak_alloc = torch.cuda.max_memory_allocated()
    after_alloc = torch.cuda.memory_allocated()

    res = {
        "persistent_state_bytes": int(state_bytes),
        "persistent_state_mib": round(state_bytes / MIB, 4),
        "peak_alloc_delta_mib": round((peak_alloc - base_alloc) / MIB, 4),
        "post_step_delta_mib": round((after_alloc - base_alloc) / MIB, 4),
    }
    del opt, tracked_params
    _clear_cuda()
    return res


def _make_7b_param() -> torch.nn.Parameter:
    p = torch.nn.Parameter(torch.randn(4096, 11008, device=DEV, dtype=torch.bfloat16) * 0.02)
    p.grad = torch.randn_like(p) * 0.01
    return p


def run_part1_7b() -> Dict[str, Dict[str, float]]:
    out: Dict[str, Dict[str, float]] = {}

    out["AdamW_bf16"] = _measure_7b_step(
        lambda: (lambda p: (torch.optim.AdamW([p], lr=3e-3, weight_decay=0.1), [p], 0))(_make_7b_param())
    )
    out["AdamW_wd32sr"] = _measure_7b_step(
        lambda: (lambda p: (BF16SRAdamW([p], lr=3e-3, weight_decay=0.1, wd_in_fp32=True, stochastic_rounding=True), [p], 0))(_make_7b_param())
    )
    out["MuonOptimized"] = _measure_7b_step(
        lambda: (lambda p: (MuonOptimized(lr=3e-3, wd=0.1, muon_params=[p], adamw_params=[]), [p], 0))(_make_7b_param())
    )
    out["MuonOptimized_wd32sr"] = _measure_7b_step(
        lambda: (lambda p: (MuonOptimized(lr=3e-3, wd=0.1, muon_params=[p], adamw_params=[], wd_in_fp32=True, stochastic_rounding=True), [p], 0))(_make_7b_param())
    )

    for rank in (128, 256):
        def build_fg(r=rank):
            p = _make_7b_param()
            opt = SubPolar(
                [{"params": [p], "lr": 6e-3}],
                lr=6e-3, rank=r, beta1=0.9, beta2=0.0, scale_mode="spectral",
                weight_decay=0.1, track_stats=False, rank_rule="fixed",
                wd_in_fp32=True, stochastic_rounding=True,
            )
            return opt, [p], 0
        out[f"SubPolar_r{rank}"] = _measure_7b_step(build_fg, warmup_steps=1)

    def build_galore(state_dtype="fp32"):
        p = _make_7b_param()
        opt = GaLoreAdamW(
            [{"params": [p], "rank": 128, "update_proj_gap": 2, "scale": 0.25, "proj_type": "std"}],
            lr=1e-2, weight_decay=0.1, state_dtype=state_dtype,
        )
        return opt, [p], 0

    out["GaLore_r128_fp32_non_svd"] = _measure_7b_step(lambda: build_galore("fp32"), warmup_steps=1)
    out["GaLore_r128_fp32_svd"] = _measure_7b_step(lambda: build_galore("fp32"), warmup_steps=2)
    out["GaLore_r128_bf16_non_svd"] = _measure_7b_step(lambda: build_galore("bf16"), warmup_steps=1)

    for label, r, sc, stype, sfront, sd in [
        ("APOLLO_r128_fp32_channel", 128, 1.0, "channel", False, "fp32"),
        ("APOLLO_r128_bf16_channel", 128, 1.0, "channel", False, "bf16"),
        ("APOLLO_r1_mini", 1, 128.0, "tensor", True, "fp32"),
    ]:
        def build_ap(r=r, sc=sc, stype=stype, sfront=sfront, sd=sd):
            p = _make_7b_param()
            opt = ApolloAdamW(
                [{"params": [p], "rank": r, "update_proj_gap": 200, "scale": sc, "scale_type": stype, "proj": "random"}],
                lr=1e-2, weight_decay=0.1, scale_front=sfront, state_dtype=sd,
            )
            return opt, [p], 0
        out[label] = _measure_7b_step(build_ap, warmup_steps=1)

    def build_poet():
        wrap = nn.Sequential(nn.Linear(11008, 4096, bias=False, device=DEV, dtype=torch.bfloat16))
        wrap, n_rep = replace_linear_with_poet(wrap, block_size=256, exclude_modules=[])
        assert n_rep == 1
        layer = wrap[0]
        layer.oft_R.grad = torch.randn_like(layer.oft_R) * 0.01
        opt = POETAdamW(
            [{"params": [layer.oft_R], "use_poet": True, "lr": 1e-3, "weight_decay": 0.0}],
            lr=1e-3, poet_scale=0.5, poet_merge_interval=400,
        )
        oft_bytes = layer.oft_R.numel() * layer.oft_R.element_size()
        opt._bench_wrap = wrap
        return opt, [layer.oft_R], oft_bytes

    poet_step = _measure_7b_step(build_poet, warmup_steps=1)
    _clear_cuda()
    opt_p, _, _ = build_poet()
    opt_p.step()
    torch.cuda.synchronize()
    base_m = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    opt_p._bench_wrap[0].merge_then_reinitialize()
    torch.cuda.synchronize()
    poet_step["merge_peak_alloc_delta_mib"] = round((torch.cuda.max_memory_allocated() - base_m) / MIB, 4)
    del opt_p
    _clear_cuda()
    out["POETX_b256"] = poet_step

    return out


def _make_60m_params() -> List[torch.nn.Parameter]:
    # 56-matrix compact Transformer (d=512, FFN=1280) hidden 2D shapes: 32x(512,512) + 16x(1280,512) + 8x(512,1280)
    ps = (
        [torch.nn.Parameter(torch.randn(512, 512, device=DEV, dtype=torch.bfloat16) * 0.02) for _ in range(32)]
        + [torch.nn.Parameter(torch.randn(1280, 512, device=DEV, dtype=torch.bfloat16) * 0.02) for _ in range(16)]
        + [torch.nn.Parameter(torch.randn(512, 1280, device=DEV, dtype=torch.bfloat16) * 0.02) for _ in range(8)]
    )
    for p in ps:
        p.grad = torch.randn_like(p) * 0.01
    return ps


def _bench_repeats(build_opt: Callable[[List[torch.nn.Parameter]], torch.optim.Optimizer], repeats: int = 5, n: int = 25, w: int = 5) -> Dict[str, float]:
    ps = _make_60m_params()
    opt = build_opt(ps)
    for _ in range(w):
        opt.step()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(n):
            opt.step()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t0) / n * 1000.0)
    del opt, ps
    _clear_cuda()
    return {
        "mean_ms": round(statistics.mean(samples), 3),
        "std_ms": round(statistics.stdev(samples), 3) if len(samples) > 1 else 0.0,
        "median_ms": round(statistics.median(samples), 3),
    }


def run_part2_60m(repeats: int = 5) -> Dict[str, Dict[str, float]]:
    ms: Dict[str, Dict[str, float]] = {}

    ms["AdamW_torch_bf16"] = _bench_repeats(lambda ps: torch.optim.AdamW(ps, lr=3e-3, weight_decay=0.1), repeats)
    ms["AdamW_wd32sr"] = _bench_repeats(lambda ps: BF16SRAdamW(ps, lr=3e-3, weight_decay=0.1, wd_in_fp32=True, stochastic_rounding=True), repeats)
    ms["MuonOptimized"] = _bench_repeats(lambda ps: MuonOptimized(lr=3e-3, wd=0.1, muon_params=ps, adamw_params=[]), repeats)
    ms["MuonOptimized_wd32sr"] = _bench_repeats(lambda ps: MuonOptimized(lr=3e-3, wd=0.1, muon_params=ps, adamw_params=[], wd_in_fp32=True, stochastic_rounding=True), repeats)

    for label, r, rule in [("SubPolar_r128", 128, "fixed"), ("SubPolar_r256", 256, "fixed"), ("SubPolar_parity", 1000, "parity")]:
        ms[label] = _bench_repeats(
            lambda ps, r=r, rule=rule: SubPolar(
                [{"params": ps, "lr": 6e-3}],
                lr=6e-3, rank=r, beta1=0.9, beta2=0.0, scale_mode="spectral",
                weight_decay=0.1, track_stats=False, rank_rule=rule,
                wd_in_fp32=True, stochastic_rounding=True,
            ),
            repeats,
        )

    for suffix, wd32 in [("", False), ("_wd32sr", True)]:
        gn = _bench_repeats(
            lambda ps, wd32=wd32: GaLoreAdamW(
                [{"params": ps, "rank": 128, "update_proj_gap": 10000, "scale": 0.25}],
                lr=1e-2, weight_decay=0.1, wd_in_fp32=wd32, stochastic_rounding=wd32,
            ),
            repeats,
        )
        gs = _bench_repeats(
            lambda ps, wd32=wd32: GaLoreAdamW(
                [{"params": ps, "rank": 128, "update_proj_gap": 1, "scale": 0.25}],
                lr=1e-2, weight_decay=0.1, wd_in_fp32=wd32, stochastic_rounding=wd32,
            ),
            repeats=max(2, min(repeats, 3)),
            n=3,
            w=1,
        )
        ms[f"GaLore_r128_normal{suffix}"] = gn
        ms[f"GaLore_r128_svd{suffix}"] = gs
        ms[f"GaLore_r128_amortized_200{suffix}"] = {
            "mean_ms": round((199.0 * gn["mean_ms"] + gs["mean_ms"]) / 200.0, 3),
            "std_ms": round(gn["std_ms"], 3),
            "median_ms": round((199.0 * gn["median_ms"] + gs["median_ms"]) / 200.0, 3),
        }

    for label, r, sc, stype, sfront in [
        ("APOLLO_r40", 40, 1.0, "channel", False),
        ("APOLLO_r96", 96, 1.0, "channel", False),
        ("APOLLO_r128", 128, 1.0, "channel", False),
        ("APOLLO_r1_mini", 1, 128.0, "tensor", True),
    ]:
        for suffix, wd32 in [("", False), ("_wd32sr", True)]:
            ms[f"{label}{suffix}"] = _bench_repeats(
                lambda ps, r=r, sc=sc, stype=stype, sfront=sfront, wd32=wd32: ApolloAdamW(
                    [{"params": ps, "rank": r, "update_proj_gap": 200, "scale": sc, "scale_type": stype, "proj": "random"}],
                    lr=1e-2, weight_decay=0.1, scale_front=sfront, wd_in_fp32=wd32, stochastic_rounding=wd32,
                ),
                repeats,
            )

    return ms


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True, help="Physical GPU index (must match CUDA_VISIBLE_DEVICES)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", required=True, help="Output JSON path")
    ap.add_argument("--allow_busy", action="store_true", help="Skip strict idle check (NOT for publishable numbers)")
    args = ap.parse_args()

    host = socket.gethostname()
    excl = {int(x) for x in os.environ.get("SUBPOLAR_EXCLUDED_GPUS", "").replace(",", " ").split() if x.strip().isdigit()}
    if args.gpu in excl:
        raise SystemExit(f"REFUSED: GPU {args.gpu} is excluded via SUBPOLAR_EXCLUDED_GPUS.")

    pre_snap = _query_gpu_snapshot(args.gpu)
    if (not args.allow_busy) and (pre_snap["memory_used_mib"] > 50 or pre_snap["utilization_gpu_pct"] > 0):
        raise SystemExit(f"REFUSED: GPU {args.gpu} is NOT idle before benchmark: {pre_snap}")

    res = {
        "env_meta": {
            "hostname": host,
            "gpu_index": args.gpu,
            "gpu_name": torch.cuda.get_device_name(0),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": _git_sha(),
            "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
            "pre_nvidia_smi": pre_snap,
        },
        "part1_7b_shape": [4096, 11008],
        "part1_7b_bf16": run_part1_7b(),
        "part2_60m_shapes": "32x(512,512) + 16x(1280,512) + 8x(512,1280)",
        "part2_60m_warmup": 5,
        "part2_60m_timed": 25,
        "part2_60m_repeats": args.repeats,
        "part2_60m_ms_per_step": run_part2_60m(repeats=args.repeats),
    }
    res["env_meta"]["post_nvidia_smi"] = _query_gpu_snapshot(args.gpu)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)

    print("=== Part 1: 7B (4096x11008) BF16 ===")
    for k, v in res["part1_7b_bf16"].items():
        extra = f" | merge_peak_delta={v['merge_peak_alloc_delta_mib']:.2f} MiB" if "merge_peak_alloc_delta_mib" in v else ""
        print(f"  {k:26s}: state={v['persistent_state_mib']:8.4f} MiB | peak_delta={v['peak_alloc_delta_mib']:8.4f} MiB{extra}")
    print("\n=== Part 2: 60M 56-matrix pure optimizer.step() ===")
    for k, v in res["part2_60m_ms_per_step"].items():
        print(f"  {k:32s}: {v['mean_ms']:7.3f} +- {v['std_ms']:5.3f} ms/step (med {v['median_ms']:7.3f})")
    print("\nsaved:", args.out)


if __name__ == "__main__":
    main()
