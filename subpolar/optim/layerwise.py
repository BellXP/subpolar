# -*- coding: utf-8 -*-
"""Opt-in layer-wise post-accumulate gradient stepping via PyTorch tensor hooks.

Allows freeing ``p.grad`` immediately after each parameter's backward gradient finishes
accumulating, eliminating the full-model O(M) GPU gradient buffer (e.g., ~8.04 GB on 4B BF16,
~16.38 GB on 8B BF16) while preserving exact left-associative BF16 microbatch accumulation.

When ``offload_grad_accum=True`` on CUDA (``--layerwise_step 2``), non-final microbatch
gradients are accumulated asynchronously on an independent CUDA transfer/accumulate stream
with pinned CPU buffers and a fixed 2-slot GPU HBM ring buffer (capped at 32,768,000 BF16
elements per slot = <= 128 MiB total), performing all BF16 additions on GPU HBM without host
synchronization stalls and remaining bit-identical (max_abs_diff == 0.0) to pure GPU
accumulation.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Set, Tuple

import torch
from torch.optim import Optimizer

_MAX_RING_ELEMENTS_LOWPREC = 32_768_000  # 32.768M * 2B = 64 MB (< 64 MiB) per slot
_MAX_RING_ELEMENTS_HIGHPREC = 16_384_000  # 16.384M * 4B = 64 MB (< 64 MiB) per slot


def _ring_cap_for_dtype(dtype: torch.dtype) -> int:
    if dtype.itemsize <= 2:
        return _MAX_RING_ELEMENTS_LOWPREC
    return _MAX_RING_ELEMENTS_HIGHPREC


class LayerwiseStepController:
    """Attach ``register_post_accumulate_grad_hook`` to step parameters layer-by-layer on backward."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        max_grad_norm: float = 0.0,
        offload_grad_accum: bool = False,
    ) -> None:
        if float(max_grad_norm) < 0.0:
            raise ValueError(f"max_grad_norm must be >= 0.0, got {max_grad_norm}")
        self.optimizer = optimizer
        self.max_grad_norm = float(max_grad_norm)
        self._offload_grad_accum = bool(offload_grad_accum)
        self._armed: bool = False
        self._grad_norm_sq: float = 0.0
        self._handles: List[Any] = []
        self._cpu_grads: Dict[int, torch.Tensor] = {}
        self._cpu_stage: Dict[torch.dtype, torch.Tensor] = {}
        self._accum_active: Set[int] = set()

        # CUDA async dual-buffer ring state for Mode 2
        self._xfer_streams: Dict[torch.device, torch.cuda.Stream] = {}
        self._ring_slots: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._ring_events: Dict[Tuple[torch.device, torch.dtype], Tuple[torch.cuda.Event, torch.cuda.Event]] = {}
        self._max_cuda_numel: Dict[Tuple[torch.device, torch.dtype], int] = {}
        self._ring_cursor: int = 0

        sub_opts = list(optimizer.opts) if hasattr(optimizer, "opts") else [optimizer]
        for sub_opt in sub_opts:
            if not callable(getattr(sub_opt, "step_param", None)):
                raise TypeError(f"Optimizer {type(sub_opt).__name__} does not implement step_param(p)")

        seen_pids: Set[int] = set()
        for sub_opt in sub_opts:
            for group in sub_opt.param_groups:
                for p in group["params"]:
                    pid = id(p)
                    if pid in seen_pids:
                        raise ValueError("Duplicate parameter id detected across optimizer groups/sub-optimizers")
                    seen_pids.add(pid)
                    if not p.requires_grad:
                        continue
                    if self._offload_grad_accum and p.is_cuda:
                        key = (p.device, p.dtype)
                        self._max_cuda_numel[key] = max(self._max_cuda_numel.get(key, 0), p.numel())
                    handle = p.register_post_accumulate_grad_hook(self._make_hook(sub_opt))
                    self._handles.append(handle)

    def _get_cpu_stage(self, g: torch.Tensor) -> torch.Tensor:
        n = g.numel()
        buf = self._cpu_stage.get(g.dtype)
        if buf is None or buf.numel() < n:
            buf = torch.empty(n, device="cpu", dtype=g.dtype)
            self._cpu_stage[g.dtype] = buf
        return buf[:n].view(g.shape)

    def _get_xfer_stream(self, device: torch.device) -> torch.cuda.Stream:
        stream = self._xfer_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._xfer_streams[device] = stream
        return stream

    def _get_ring(
        self, device: torch.device, dtype: torch.dtype, needed: int
    ) -> Tuple[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.cuda.Event, torch.cuda.Event], int]:
        key = (device, dtype)
        cap = _ring_cap_for_dtype(dtype)
        slots = self._ring_slots.get(key)
        events = self._ring_events.get(key)
        if slots is None or events is None:
            alloc_len = min(max(self._max_cuda_numel.get(key, 0), needed), cap)
            s0 = torch.empty(alloc_len, device=device, dtype=dtype)
            s1 = torch.empty(alloc_len, device=device, dtype=dtype)
            e0 = torch.cuda.Event()
            e1 = torch.cuda.Event()
            slots = (s0, s1)
            events = (e0, e1)
            self._ring_slots[key] = slots
            self._ring_events[key] = events
        return slots, events, min(cap, slots[0].numel())

    def _accumulate_offloaded_cuda(self, pid: int, g: torch.Tensor) -> None:
        dev = g.device
        dtype = g.dtype
        g_cont = g if g.is_contiguous() else g.contiguous()
        g_flat = g_cont.view(-1)
        cur_stream = torch.cuda.current_stream(dev)
        xfer_stream = self._get_xfer_stream(dev)

        acc = self._cpu_grads.get(pid)
        if acc is None or acc.shape != g_cont.shape or acc.dtype != dtype or not acc.is_pinned():
            acc = torch.empty(g_cont.shape, device="cpu", dtype=dtype, pin_memory=True)
            self._cpu_grads[pid] = acc
        acc_flat = acc.view(-1)

        xfer_stream.wait_stream(cur_stream)
        if pid not in self._accum_active:
            with torch.cuda.stream(xfer_stream):
                acc_flat.copy_(g_flat, non_blocking=True)
            g_cont.record_stream(xfer_stream)
            self._accum_active.add(pid)
            return

        n_total = g_flat.numel()
        slots, events, chunk_len = self._get_ring(dev, dtype, n_total)
        with torch.cuda.stream(xfer_stream):
            for s0 in range(0, n_total, chunk_len):
                e0 = min(s0 + chunk_len, n_total)
                w = e0 - s0
                slot_idx = self._ring_cursor & 1
                self._ring_cursor += 1
                events[slot_idx].wait(xfer_stream)
                slot = slots[slot_idx][:w]
                slot.copy_(acc_flat[s0:e0], non_blocking=True)
                slot.add_(g_flat[s0:e0])
                acc_flat[s0:e0].copy_(slot, non_blocking=True)
                events[slot_idx].record(xfer_stream)
        g_cont.record_stream(xfer_stream)

    def _finalize_offloaded_cuda(self, pid: int, p: torch.Tensor) -> None:
        g = p.grad
        dev = g.device
        dtype = g.dtype
        g_cont = g if g.is_contiguous() else g.contiguous()
        if g_cont is not g:
            p.grad = g_cont
        g_flat = g_cont.view(-1)
        cur_stream = torch.cuda.current_stream(dev)
        xfer_stream = self._get_xfer_stream(dev)
        cur_stream.wait_stream(xfer_stream)

        acc_flat = self._cpu_grads[pid].view(-1)
        n_total = g_flat.numel()
        slots, events, chunk_len = self._get_ring(dev, dtype, n_total)
        for s0 in range(0, n_total, chunk_len):
            e0 = min(s0 + chunk_len, n_total)
            w = e0 - s0
            slot_idx = self._ring_cursor & 1
            self._ring_cursor += 1
            events[slot_idx].wait(cur_stream)
            slot = slots[slot_idx][:w]
            slot.copy_(acc_flat[s0:e0], non_blocking=True)
            g_flat[s0:e0].add_(slot)
            events[slot_idx].record(cur_stream)
        self._accum_active.discard(pid)

    def _make_hook(self, owner_opt: Any):
        @torch.no_grad()
        def _hook(p: torch.Tensor) -> None:
            if p.grad is None:
                return
            pid = id(p)
            if not self._armed:
                if self._offload_grad_accum:
                    g = p.grad
                    if g.is_cuda:
                        self._accumulate_offloaded_cuda(pid, g)
                    else:
                        if pid not in self._accum_active:
                            acc = self._cpu_grads.get(pid)
                            if acc is None or acc.shape != g.shape or acc.dtype != g.dtype:
                                acc = torch.empty(g.shape, device="cpu", dtype=g.dtype)
                                self._cpu_grads[pid] = acc
                            acc.copy_(g, non_blocking=False)
                            self._accum_active.add(pid)
                        else:
                            stage = self._get_cpu_stage(g)
                            stage.copy_(g, non_blocking=False)
                            self._cpu_grads[pid].add_(stage)
                    p.grad = None
                return

            if self._offload_grad_accum and pid in self._accum_active:
                if p.grad.is_cuda:
                    self._finalize_offloaded_cuda(pid, p)
                else:
                    acc_gpu = self._cpu_grads[pid].to(device=p.device, non_blocking=False)
                    acc_gpu.add_(p.grad)
                    p.grad = acc_gpu
                    self._accum_active.discard(pid)

            gn = float(torch.linalg.vector_norm(p.grad, dtype=torch.float32).item())
            self._grad_norm_sq += gn * gn
            if self.max_grad_norm > 0.0 and gn > self.max_grad_norm:
                p.grad.mul_(self.max_grad_norm / (gn + 1e-12))

            owner_opt.step_param(p)
            p.grad = None

        return _hook

    def arm_step(self, armed: bool = True) -> None:
        self._armed = bool(armed)

    @contextmanager
    def step_on_backward(self, armed: bool = True) -> Iterator[LayerwiseStepController]:
        self._armed = bool(armed)
        try:
            yield self
        finally:
            self._armed = False

    def reset_accum(self) -> None:
        self._accum_active.clear()
        self._grad_norm_sq = 0.0

    def pop_grad_norm(self) -> float:
        gnorm = math.sqrt(self._grad_norm_sq)
        self._grad_norm_sq = 0.0
        return gnorm

    def remove(self) -> None:
        for stream in self._xfer_streams.values():
            stream.synchronize()
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._cpu_grads.clear()
        self._cpu_stage.clear()
        self._accum_active.clear()
        self._ring_slots.clear()
        self._ring_events.clear()
        self._xfer_streams.clear()
        self._max_cuda_numel.clear()
        self._armed = False
        self._grad_norm_sq = 0.0

    def __enter__(self) -> LayerwiseStepController:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove()


__all__ = ["LayerwiseStepController"]
