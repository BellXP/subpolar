# -*- coding: utf-8 -*-
"""Memory-efficient chunked lm_head cross-entropy avoiding O(B * T * V) FP32 logit spikes."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def _zero_connected(hidden_states: torch.Tensor, lm_head_weight: torch.Tensor, lm_head_bias: Optional[torch.Tensor]) -> torch.Tensor:
    z = (hidden_states.reshape(-1)[:1].float().sum() * 0.0) + (
        lm_head_weight.reshape(-1)[:1].float().sum() * 0.0
    )
    if lm_head_bias is not None:
        z = z + (lm_head_bias.reshape(-1)[:1].float().sum() * 0.0)
    return z


def chunked_lm_head_ce(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    lm_head_bias: Optional[torch.Tensor] = None,
    chunk_tokens: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute causal-LM shifted cross-entropy in token chunks with gradient checkpointing.

    Avoids materializing the full ``(B, T, V)`` FP32 logits tensor (saving 20-30 GB on
    large-vocabulary models such as Qwen3's 151,936-token vocab) while remaining
    mathematically and gradient-equivalent to full-tensor ``F.cross_entropy``.
    """
    if hidden_states.ndim != 3:
        raise ValueError(f"hidden_states must be 3D (B, T, D), got shape {tuple(hidden_states.shape)}")
    if labels.ndim != 2:
        raise ValueError(f"labels must be 2D (B, T), got shape {tuple(labels.shape)}")
    chunk_tokens = int(chunk_tokens)
    if chunk_tokens < 1:
        raise ValueError(f"chunk_tokens must be >= 1, got {chunk_tokens}")

    if hidden_states.shape[1] < 2 or labels.shape[1] < 2:
        return _zero_connected(hidden_states, lm_head_weight, lm_head_bias)

    h = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
    y = labels[:, 1:].reshape(-1)
    n_tok = h.size(0)
    if n_tok == 0:
        return _zero_connected(hidden_states, lm_head_weight, lm_head_bias)

    valid_mask = y != ignore_index
    valid_count = valid_mask.sum()
    if int(valid_count.item()) == 0:
        return _zero_connected(hidden_states, lm_head_weight, lm_head_bias)

    use_ckpt = torch.is_grad_enabled() and (
        h.requires_grad
        or lm_head_weight.requires_grad
        or (lm_head_bias is not None and lm_head_bias.requires_grad)
    )

    def _ce_chunk(h_c: torch.Tensor, w: torch.Tensor, y_c: torch.Tensor, b: Optional[torch.Tensor]) -> torch.Tensor:
        if (not torch.is_autocast_enabled()) and (h_c.dtype != w.dtype):
            h_c = h_c.to(w.dtype)
        logits_c = F.linear(h_c, w, b).float()
        return F.cross_entropy(logits_c, y_c, ignore_index=ignore_index, reduction="sum")

    loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n_tok, chunk_tokens):
        end = min(start + chunk_tokens, n_tok)
        h_c = h[start:end]
        y_c = y[start:end]
        if use_ckpt:
            c_loss = checkpoint(_ce_chunk, h_c, lm_head_weight, y_c, lm_head_bias, use_reentrant=False)
        else:
            c_loss = _ce_chunk(h_c, lm_head_weight, y_c, lm_head_bias)
        loss_sum = loss_sum + c_loss

    return loss_sum / valid_count.to(torch.float32)


def _unwrap_for_chunked_ce(model: nn.Module) -> Optional[nn.Module]:
    cur = model
    for _ in range(8):
        cname = type(cur).__name__.lower()
        if any(k in cname for k in ("poet", "distributeddataparallel", "fullysharded", "fsdp")):
            return None
        if hasattr(cur, "prompt_encoder"):
            return None
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            try:
                nxt = cur.get_base_model()
                if nxt is not None and nxt is not cur:
                    cur = nxt
                    continue
            except Exception:
                return None
        if hasattr(cur, "_orig_mod"):
            nxt = cur._orig_mod
            if nxt is not None and nxt is not cur:
                cur = nxt
                continue
        break
    if hasattr(cur, "model") and hasattr(cur, "lm_head"):
        return cur
    return None


def _chunked_module_head_ce(
    hidden_states: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    chunk_tokens: int = 1024,
    ignore_index: int = -100,
) -> torch.Tensor:
    if hidden_states.shape[1] < 2 or labels.shape[1] < 2:
        return hidden_states.reshape(-1)[:1].float().sum() * 0.0
    h = hidden_states[:, :-1, :].reshape(-1, hidden_states.size(-1))
    y = labels[:, 1:].reshape(-1)
    n_tok = h.size(0)
    if n_tok == 0:
        return hidden_states.reshape(-1)[:1].float().sum() * 0.0
    valid_count = (y != ignore_index).sum()
    if int(valid_count.item()) == 0:
        return h.reshape(-1)[:1].float().sum() * 0.0

    def _head_ce(h_c: torch.Tensor, y_c: torch.Tensor) -> torch.Tensor:
        logits_c = lm_head(h_c).float()
        return F.cross_entropy(logits_c, y_c, ignore_index=ignore_index, reduction="sum")

    use_ckpt = torch.is_grad_enabled() and (h.requires_grad or any(p.requires_grad for p in lm_head.parameters()))
    loss_sum = torch.zeros((), device=h.device, dtype=torch.float32)
    for start in range(0, n_tok, int(chunk_tokens)):
        end = min(start + int(chunk_tokens), n_tok)
        h_c = h[start:end]
        y_c = y[start:end]
        if use_ckpt:
            c_loss = checkpoint(_head_ce, h_c, y_c, use_reentrant=False)
        else:
            c_loss = _head_ce(h_c, y_c)
        loss_sum = loss_sum + c_loss
    return loss_sum / valid_count.to(torch.float32)


def forward_causal_lm_chunked_ce(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    labels: torch.Tensor,
    chunk_tokens: int = 1024,
) -> torch.Tensor:
    """Forward a CausalLM through its backbone + chunked ``lm_head`` CE loss.

    Supports HF ``PreTrainedModel`` (``Qwen3ForCausalLM``, ``LlamaForCausalLM``),
    custom ``peft_pretraining.LlamaForCausalLM``, and ``PEFT`` LoRA/DoRA/PiSSA wrappers.
    Safely falls back to ``model(..., labels=labels).loss`` for special wrappers such
    as ``POETModel`` or distributed wrappers.
    """
    core = _unwrap_for_chunked_ce(model)
    if core is None:
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss

    backbone_kwargs = {"input_ids": input_ids, "use_cache": False, "return_dict": True}
    if attention_mask is not None:
        backbone_kwargs["attention_mask"] = attention_mask
    outputs = core.model(**backbone_kwargs)
    hidden_states = outputs.last_hidden_state if hasattr(outputs, "last_hidden_state") else outputs[0]

    lm_head = core.lm_head
    if (
        hasattr(lm_head, "weight")
        and isinstance(lm_head.weight, torch.Tensor)
        and not hasattr(lm_head, "lora_A")
        and not hasattr(lm_head, "modules_to_save")
    ):
        return chunked_lm_head_ce(
            hidden_states,
            lm_head.weight,
            labels,
            lm_head_bias=getattr(lm_head, "bias", None),
            chunk_tokens=chunk_tokens,
        )
    return _chunked_module_head_ce(hidden_states, lm_head, labels, chunk_tokens=chunk_tokens)
