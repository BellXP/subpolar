#!/usr/bin/env python3
"""Steady-state gradient singular-value spectrum probe for trained causal LM checkpoints.

Loads one or more checkpoints and measures exact FP32 gradient singular-value spectra
(erank/d_min, srank/d_min, cumulative spectral energy E_k) over independent token batches
using the same estimator as benchmarks/probes/run_spectrum_drift_probes.py.

No optimizer step is taken (pure read-only measurement w.r.t. checkpoints).

Usage:
  python benchmarks/probes/probe_ckpt_spectrum.py \
    --ckpt adamw_fp32@16000=/path/to/ckpt_16k \
    --ckpt subpolar_r512@16000=/path/to/ckpt_16k \
    --data_bin data/fineweb-edu-qwen3-u32/train_4b.bin \
    --out runs/steady_spectrum.json
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (REPO_ROOT, REPO_ROOT / "examples" / "pretrain", REPO_ROOT / "examples" / "sft", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

SEQ_LEN, MICRO_BS, GRAD_ACCUM, N_BATCHES = 1024, 32, 16, 3


def _parse_step_from_label(label: str, default_step: int) -> int:
    if "@" in label:
        tail = label.rsplit("@", 1)[1].strip()
        if tail.isdigit():
            return int(tail)
    return int(default_step)


def measure_ckpt(
    label: str,
    ckpt_dir: str,
    data_bin: str,
    device: Any,
    seed: int,
    step: int,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM

    from drift_tracker import select_probe_modules
    from run_spectrum_drift_probes import _aggregate_step_spectra, _cleanup_cuda, analyze_probe_gradients
    from subpolar.optim import forward_causal_lm_chunked_ce

    arr = np.memmap(data_bin, dtype=np.uint32, mode="r")
    max_start = len(arr) - SEQ_LEN - 1
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, torch_dtype=torch.bfloat16).to(device=device)
    model.train()
    for p in model.parameters():
        p.requires_grad_(True)
    probes = select_probe_modules(model)

    def _one_batch(batch_rng: torch.Generator) -> Dict[str, Any]:
        model.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(GRAD_ACCUM):
            ix = torch.randint(0, max_start, (MICRO_BS,), generator=batch_rng).tolist()
            x = torch.from_numpy(np.stack([arr[i : i + SEQ_LEN] for i in ix]).astype(np.int64)).to(device)
            loss = forward_causal_lm_chunked_ce(model, x, torch.ones_like(x), x, chunk_tokens=1024)
            (loss / GRAD_ACCUM).backward()
            loss_acc += float(loss.detach().item()) / GRAD_ACCUM
            del x, loss
        spec = analyze_probe_gradients(probes)
        spec["loss"] = round(loss_acc, 6)
        model.zero_grad(set_to_none=True)
        return spec

    probe_rng = torch.Generator(device="cpu").manual_seed(seed + 2000 + step * 101)
    batches = [_one_batch(probe_rng) for _ in range(N_BATCHES)]
    agg = _aggregate_step_spectra(batches)
    agg["ckpt_label"] = label
    agg["ckpt_dir"] = ckpt_dir
    agg["train_step"] = step
    del model, probes
    _cleanup_cuda()
    return agg


def main() -> None:
    ap = argparse.ArgumentParser(description="Measure steady-state gradient singular-value spectra of checkpoints.")
    ap.add_argument("--ckpt", action="append", required=True, help="label=path (repeatable; label@<step> sets train_step).")
    ap.add_argument("--out", required=True, help="Output JSON path.")
    ap.add_argument(
        "--data_bin",
        default=os.environ.get("SUBPOLAR_FINEWEB_BIN", "data/fineweb-edu-qwen3-u32/train_4b.bin"),
        help="Path to uint32 pretokenized token binary.",
    )
    ap.add_argument("--step", type=int, default=6000, help="Default train step when label has no @<step> suffix.")
    ap.add_argument("--gpu", type=int, default=None, help="Optional CUDA GPU index.")
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    import torch

    assert torch.cuda.is_available(), "CUDA required"
    if args.gpu is not None and not os.environ.get("CUDA_VISIBLE_DEVICES", "").strip():
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda:0")

    if not Path(args.data_bin).exists():
        raise FileNotFoundError(
            f"Token binary not found: {args.data_bin}. Pass --data_bin or set SUBPOLAR_FINEWEB_BIN."
        )

    res: Dict[str, Any] = {
        "meta": {
            "hostname": os.uname().nodename if hasattr(os, "uname") else os.environ.get("COMPUTERNAME", "unknown"),
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "gpu": torch.cuda.get_device_name(device),
            "seed": args.seed,
            "dataset": args.data_bin,
            "total_bs": MICRO_BS * GRAD_ACCUM,
            "seq_len": SEQ_LEN,
            "n_batches": N_BATCHES,
            "estimator": "run_spectrum_drift_probes.analyze_probe_gradients + _aggregate_step_spectra",
            "note": "Steady-state gradient singular-value spectrum measured on saved checkpoints; no optimizer step taken.",
        },
        "steady_state_spectra": {},
    }
    for item in args.ckpt:
        label, path = item.split("=", 1)
        if not Path(path).exists():
            res["steady_state_spectra"][label] = {"error": f"missing {path}"}
            continue
        ckpt_step = _parse_step_from_label(label, args.step)
        res["steady_state_spectra"][label] = measure_ckpt(label, path, args.data_bin, device, args.seed, ckpt_step)
        entry = res["steady_state_spectra"][label]
        print(
            f"[probe_ckpt] {label} (step={ckpt_step}): erank/d_min={entry.get('mean_erank_over_dmin')} "
            f"E8={entry.get('E_8')} E64={entry.get('E_64')}",
            flush=True,
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"[probe_ckpt] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
