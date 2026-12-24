# -*- coding: utf-8 -*-
"""Zero-persistent-VRAM weight drift & update-spectrum tracker for Qwen3 / LLaMA SFT and GRPO."""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Any, Dict, List, Optional

import torch


def select_probe_modules(model: torch.nn.Module) -> "OrderedDict[str, torch.nn.Module]":
    """Select 9 canonical hidden matrices: layers {0, L//2, L-1} x {self_attn.q_proj, self_attn.o_proj, mlp.down_proj}."""
    base = model
    if hasattr(base, "base_model") and hasattr(base.base_model, "model"):
        base = base.base_model.model
    layers = getattr(getattr(base, "model", base), "layers", None)
    if layers is None or len(layers) == 0:
        return OrderedDict()
    n_layers = len(layers)
    probe_layers = sorted({0, n_layers // 2, n_layers - 1})
    probe_projs = ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj")
    probes: "OrderedDict[str, torch.nn.Module]" = OrderedDict()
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
            if ok and (hasattr(mod, "get_delta_weight") or hasattr(mod, "weight")):
                probes[f"model.layers.{layer_idx}.{proj_path}"] = mod
    return probes


def _is_lora_module(mod: torch.nn.Module) -> bool:
    return hasattr(mod, "get_delta_weight")


def _extract_lora_delta_fp32(mod: torch.nn.Module) -> torch.Tensor:
    """Extract exact FP32 LoRA delta weight without BF16 matmul output quantization."""
    adapters = getattr(mod, "active_adapters", None)
    if not adapters:
        a = getattr(mod, "active_adapter", "default")
        adapters = list(a) if isinstance(a, (list, tuple)) else [a]

    use_dora = getattr(mod, "use_dora", {})
    has_ab = hasattr(mod, "lora_A") and hasattr(mod, "lora_B") and hasattr(mod, "scaling")
    fan_in_fan_out = bool(getattr(mod, "fan_in_fan_out", False))

    total: Optional[torch.Tensor] = None
    for a in adapters:
        is_dora = bool(use_dora.get(a, False)) if isinstance(use_dora, dict) else False
        if has_ab and (not is_dora) and a in mod.lora_A and a in mod.lora_B and a in mod.scaling:
            w_a = mod.lora_A[a].weight.detach().float()
            w_b = mod.lora_B[a].weight.detach().float()
            delta = w_b @ w_a
            if fan_in_fan_out:
                delta = delta.T
            delta = delta * float(mod.scaling[a])
        else:
            delta = mod.get_delta_weight(a).detach().float()
        total = delta if total is None else (total + delta)
    if total is None:
        raise RuntimeError("No active adapter delta found on PEFT module")
    return total


def compute_sv_metrics(sv: torch.Tensor) -> Dict[str, float]:
    """Compute Frobenius norm, spectral norm, Roy-Vetterli effective rank, and stable rank from SVD vals."""
    if sv.numel() == 0:
        return dict(frob=0.0, spec=0.0, erank=0.0, srank=0.0)
    sv_pos = sv.clamp_min(0.0)
    s_sum = float(sv_pos.sum().item())
    if s_sum <= 1e-12:
        return dict(frob=0.0, spec=0.0, erank=0.0, srank=0.0)
    frob = float(torch.linalg.vector_norm(sv_pos).item())
    spec = float(sv_pos[0].item())
    p = sv_pos / s_sum
    nz = p > 1e-12
    entropy = float((-(p[nz] * p[nz].log()).sum()).item())
    erank = float(math.exp(entropy))
    srank = float((sv_pos.square().sum() / sv_pos[0].square().clamp_min(1e-24)).item())
    return dict(frob=frob, spec=spec, erank=erank, srank=srank)


class DriftTracker:
    """CPU-backed cumulative weight drift (W_t - W_0) and per-step update (W_t - W_{t-1}) tracker.

    Stores baseline/previous snapshots strictly on CPU so persistent GPU VRAM overhead is 0.00 MiB.
    Supports both full-parameter BF16 models and PEFT LoRA/DoRA/PiSSA adapters.
    """

    def __init__(self, model: torch.nn.Module) -> None:
        self.probes = select_probe_modules(model)
        self._is_lora: Dict[str, bool] = {}
        self._w0_cpu: Dict[str, Optional[torch.Tensor]] = {}
        self._w_prev_cpu: Dict[str, torch.Tensor] = {}
        self._last_per_probe: Dict[str, Dict[str, Any]] = {}

        with torch.no_grad():
            for name, mod in self.probes.items():
                is_lora = _is_lora_module(mod)
                self._is_lora[name] = is_lora
                if is_lora:
                    d0 = _extract_lora_delta_fp32(mod).cpu()
                    # Standard LoRA starts at exact 0 (store None); PiSSA starts non-zero
                    if float(d0.abs().max().item()) > 0.0:
                        self._w0_cpu[name] = d0.clone()
                        self._w_prev_cpu[name] = d0
                    else:
                        self._w0_cpu[name] = None
                        self._w_prev_cpu[name] = torch.zeros_like(d0)
                else:
                    w0 = mod.weight.detach().to(device="cpu", dtype=mod.weight.dtype).clone()
                    self._w0_cpu[name] = w0
                    self._w_prev_cpu[name] = w0.clone()

    @torch.no_grad()
    def step_end(self, step: int, *, skipped: bool = False) -> Dict[str, Optional[float]]:
        if not self.probes:
            return {}

        upd_specs: List[float] = []
        upd_frobs: List[float] = []
        drift_frobs: List[float] = []
        drift_specs: List[float] = []
        drift_eranks: List[float] = []
        drift_sranks: List[float] = []
        per_probe: Dict[str, Dict[str, Any]] = {}

        for name, mod in self.probes.items():
            is_lora = self._is_lora[name]
            if is_lora:
                cur = _extract_lora_delta_fp32(mod)
                w0_cpu = self._w0_cpu[name]
                if w0_cpu is None:
                    drift = cur
                else:
                    drift = cur - w0_cpu.to(device=cur.device, dtype=torch.float32)
            else:
                cur_raw = mod.weight.detach()
                cur = cur_raw.float()
                w0_cpu = self._w0_cpu[name]
                assert w0_cpu is not None
                drift = cur - w0_cpu.to(device=cur.device, dtype=torch.float32)

            drift_sv = torch.linalg.svdvals(drift)
            dm = compute_sv_metrics(drift_sv)
            drift_frobs.append(dm["frob"])
            drift_specs.append(dm["spec"])
            drift_eranks.append(dm["erank"])
            drift_sranks.append(dm["srank"])

            probe_rec: Dict[str, Any] = {
                "step": int(step),
                "drift_frob": round(dm["frob"], 6),
                "drift_spec": round(dm["spec"], 6),
                "drift_erank": round(dm["erank"], 4),
                "drift_srank": round(dm["srank"], 4),
                "top64_sv": [round(float(x), 6) for x in drift_sv[:64].detach().cpu().tolist()],
            }
            del drift, drift_sv

            if not skipped:
                prev_cpu = self._w_prev_cpu[name]
                upd = cur - prev_cpu.to(device=cur.device, dtype=torch.float32)
                upd_sv = torch.linalg.svdvals(upd)
                upd_frob = float(torch.linalg.vector_norm(upd_sv).item())
                upd_spec = float(upd_sv[0].item()) if upd_sv.numel() > 0 else 0.0
                upd_frobs.append(upd_frob)
                upd_specs.append(upd_spec)
                probe_rec["upd_frob"] = round(upd_frob, 6)
                probe_rec["upd_spec"] = round(upd_spec, 6)
                del upd, upd_sv
                if is_lora:
                    self._w_prev_cpu[name] = cur.detach().cpu()
                else:
                    self._w_prev_cpu[name] = mod.weight.detach().to(device="cpu", dtype=mod.weight.dtype).clone()
            else:
                probe_rec["upd_frob"] = None
                probe_rec["upd_spec"] = None

            per_probe[name] = probe_rec
            del cur

        self._last_per_probe = per_probe
        n = float(len(self.probes))
        out: Dict[str, Optional[float]] = {
            "upd_spec_mean": (round(sum(upd_specs) / len(upd_specs), 6) if upd_specs else None),
            "upd_spec_max": (round(max(upd_specs), 6) if upd_specs else None),
            "upd_frob_mean": (round(sum(upd_frobs) / len(upd_frobs), 6) if upd_frobs else None),
            "drift_frob_mean": round(sum(drift_frobs) / n, 6),
            "drift_spec_mean": round(sum(drift_specs) / n, 6),
            "drift_erank_mean": round(sum(drift_eranks) / n, 4),
            "drift_srank_mean": round(sum(drift_sranks) / n, 4),
        }
        return out

    def final_summary(self) -> Dict[str, Dict[str, Any]]:
        return dict(self._last_per_probe)


__all__ = ["DriftTracker", "compute_sv_metrics", "select_probe_modules"]
