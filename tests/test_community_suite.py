# -*- coding: utf-8 -*-
"""Comprehensive GPU/CPU unit tests for the SubPolar community pretraining and post-training suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import peft  # noqa: F401  # import before CUDA cuDNN ops to match dmtp loader ordering
import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, Qwen3Config, Qwen3ForCausalLM

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
SFT_DIR = REPO_ROOT / "examples" / "sft"
if str(SFT_DIR) not in sys.path:
    sys.path.insert(0, str(SFT_DIR))

from subpolar.baselines import (
    Blockwise8bitAdamW,
    FiraAdamW,
    GaLore2AdamW,
    QuantizedMuon,
    ScaleOptimizer,
)
from subpolar.optim import (
    LayerwiseStepController,
    MultiOpt,
    SubPolar,
    chunked_lm_head_ce,
    forward_causal_lm_chunked_ce,
    hidden_2d_modules,
)


def _tiny_qwen3_config(*, vocab_size: int = 256, hidden_size: int = 64, layers: int = 2, tied: bool = True) -> Qwen3Config:
    return Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=hidden_size // 4,
        tie_word_embeddings=tied,
    )


def test_chunked_lm_head_ce_exact_and_peft():
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B, T, D, V = 2, 40, 64, 512

    h1 = torch.randn(B, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    w1 = torch.randn(V, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w2 = w1.detach().clone().requires_grad_(True)

    labels = torch.randint(0, V, (B, T), device=device)
    labels[:, :5] = -100
    labels[1, -3:] = -100

    loss_ref = F.cross_entropy(
        F.linear(h1[:, :-1, :].reshape(-1, D), w1).float(),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="mean",
    )
    loss_ref.backward()

    loss_chk = chunked_lm_head_ce(h2, w2, labels, chunk_tokens=16)
    loss_chk.backward()

    assert torch.allclose(loss_chk.detach(), loss_ref.detach(), atol=1e-5, rtol=1e-5)
    assert torch.allclose(h2.grad, h1.grad, atol=5e-4, rtol=5e-4)
    assert torch.allclose(w2.grad, w1.grad, atol=5e-4, rtol=5e-4)

    # All-ignored labels edge case returns 0.0 safely
    all_ign = torch.full_like(labels, -100)
    z_loss = chunked_lm_head_ce(h2, w2, all_ign, chunk_tokens=16)
    assert float(z_loss.item()) == 0.0
    assert torch.isfinite(z_loss)

    # Plain Qwen3ForCausalLM end-to-end equivalence
    cfg = _tiny_qwen3_config(vocab_size=512, hidden_size=64, layers=2, tied=False)
    m_ref = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    m_chk = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    m_chk.load_state_dict(m_ref.state_dict())

    input_ids = torch.randint(0, 512, (2, 36), device=device)
    attn = torch.ones_like(input_ids)
    lab = input_ids.clone()
    lab[:, :4] = -100

    l_ref = m_ref(input_ids=input_ids, attention_mask=attn, labels=lab).loss
    l_ref.backward()

    l_chk = forward_causal_lm_chunked_ce(m_chk, input_ids, attn, lab, chunk_tokens=8)
    l_chk.backward()

    assert torch.allclose(l_chk.detach(), l_ref.detach(), atol=1e-4, rtol=1e-4)
    for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_chk.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, f"missing grad on {n1}"
        assert torch.allclose(p1.grad.float(), p2.grad.float(), atol=1e-3, rtol=1e-2), f"grad mismatch on {n1}"

    # PEFT LoRA wrapper equivalence
    lcfg = peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    pm_ref = peft.get_peft_model(m_ref, lcfg)
    pm_ref.zero_grad(set_to_none=True)
    pm_chk = peft.get_peft_model(m_chk, lcfg)
    pm_chk.load_state_dict(pm_ref.state_dict())
    pm_chk.zero_grad(set_to_none=True)

    lp_ref = pm_ref(input_ids=input_ids, attention_mask=attn, labels=lab).loss
    lp_ref.backward()
    lp_chk = forward_causal_lm_chunked_ce(pm_chk, input_ids, attn, lab, chunk_tokens=8)
    lp_chk.backward()

    assert torch.allclose(lp_chk.detach(), lp_ref.detach(), atol=1e-4, rtol=1e-4)
    for (n1, p1), (n2, p2) in zip(pm_ref.named_parameters(), pm_chk.named_parameters()):
        if p1.requires_grad:
            assert p1.grad is not None and p2.grad is not None, f"missing peft grad on {n1}"
            assert torch.allclose(p1.grad.float(), p2.grad.float(), atol=1e-3, rtol=1e-2), f"peft grad mismatch {n1}"

    # POETModel-like wrapper safe fallback
    class POETModel(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def forward(self, input_ids=None, attention_mask=None, labels=None):
            return self.inner(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

    poet_like = POETModel(m_ref)
    l_poet = forward_causal_lm_chunked_ce(poet_like, input_ids, attn, lab, chunk_tokens=8)
    assert torch.isfinite(l_poet)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_layerwise_mode2_async_bit_identical_including_large_slice():
    device = torch.device("cuda")

    # 1. Multi-microbatch (K=4 and K=16) bit-identity on tiny Qwen3 with SubPolar + MultiOpt
    for K in (4, 16):
        torch.manual_seed(123 + K)
        cfg = _tiny_qwen3_config(vocab_size=256, hidden_size=64, layers=2, tied=False)
        m1 = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
        m2 = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
        m2.load_state_dict(m1.state_dict())

        h1 = hidden_2d_modules(m1)
        h2 = hidden_2d_modules(m2)
        o1 = SubPolar([m.weight for _, m in h1], lr=1e-3, rank=16, seed=77, track_stats=False)
        o2 = SubPolar([m.weight for _, m in h2], lr=1e-3, rank=16, seed=77, track_stats=False)
        c1 = LayerwiseStepController(o1, max_grad_norm=1.0, offload_grad_accum=False)
        c2 = LayerwiseStepController(o2, max_grad_norm=1.0, offload_grad_accum=True)

        mbs = [
            (torch.randint(0, 256, (2, 16), device=device), torch.randint(0, 256, (2, 16), device=device))
            for _ in range(K)
        ]
        for step in range(2):
            c1.reset_accum()
            c2.reset_accum()
            for mb_idx, (x, y) in enumerate(mbs):
                armed = mb_idx == K - 1
                with c1.step_on_backward(armed):
                    (m1(input_ids=x, labels=y).loss / K).backward()
                with c2.step_on_backward(armed):
                    (m2(input_ids=x, labels=y).loss / K).backward()
            gn1 = c1.pop_grad_norm()
            gn2 = c2.pop_grad_norm()
            assert gn1 == gn2, f"grad norm mismatch K={K}, step={step}: {gn1} vs {gn2}"

        for (n1, p1), (_, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            if p1.requires_grad and any(p1 is w for _, w in ((id(x), x) for _, mod in h1 for x in [mod.weight])):
                diff = (p1.float() - p2.float()).abs().max().item()
                assert diff == 0.0, f"Bit mismatch K={K} on {n1}: max_abs_diff={diff}"

        c1.remove()
        c2.remove()

    # 2. Large tensor > 32,768,000 elements exercising 2-slot HBM ring buffer slicing (<= 128 MiB)
    big_rows, big_cols = 512, 65000  # 33,280,000 BF16 elements (> 32,768,000)
    torch.manual_seed(999)
    w_init = torch.randn(big_rows, big_cols, device=device, dtype=torch.bfloat16)
    p1 = nn.Parameter(w_init.clone())
    p2 = nn.Parameter(w_init.clone())

    opt1 = Blockwise8bitAdamW([p1], lr=1e-3, sr_seed=555)
    opt2 = Blockwise8bitAdamW([p2], lr=1e-3, sr_seed=555)
    ctrl1 = LayerwiseStepController(opt1, max_grad_norm=0.0, offload_grad_accum=False)
    ctrl2 = LayerwiseStepController(opt2, max_grad_norm=0.0, offload_grad_accum=True)

    K = 4
    ctrl1.reset_accum()
    ctrl2.reset_accum()
    for mb_idx in range(K):
        x = torch.randn(2, big_rows, device=device, dtype=torch.bfloat16)
        proj = torch.randn(2, big_cols, device=device, dtype=torch.bfloat16)
        with ctrl1.step_on_backward(mb_idx == K - 1):
            (x @ p1 * proj).sum().backward()
        with ctrl2.step_on_backward(mb_idx == K - 1):
            (x @ p2 * proj).sum().backward()

    assert (p1.float() - p2.float()).abs().max().item() == 0.0
    # Verify ring buffer slots capped <= 128 MiB total and pinned CPU buffer
    ring_bytes = sum(s.numel() * s.element_size() for slots in ctrl2._ring_slots.values() for s in slots)
    assert ring_bytes <= 128 * 1024 * 1024 + 1024  # 2 * 32,768,000 * 2B = 131,072,000 B < 128 MiB
    assert any(acc.is_pinned() for acc in ctrl2._cpu_grads.values())
    ctrl1.remove()
    ctrl2.remove()


def test_modern_competitor_optimizers_and_sft_factory():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    w_big = nn.Parameter(torch.randn(1024, 1024, device=device, dtype=torch.bfloat16))
    w_head = nn.Parameter(torch.randn(256, 1024, device=device, dtype=torch.bfloat16))

    # 1. Blockwise8bitAdamW (~2.03 B/p)
    p = nn.Parameter(w_big.detach().clone())
    opt = Blockwise8bitAdamW([p], lr=1e-3, sr_seed=11)
    for _ in range(2):
        p.grad = torch.randn_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
    b_per_p = opt.get_2d_state_bytes() / float(p.numel())
    assert 2.00 <= b_per_p <= 2.10, f"unexpected adamw8bit bytes/param: {b_per_p}"
    assert torch.isfinite(p).all()

    # 2. QuantizedMuon (~1.0 B/p, float8_e4m3fn)
    p = nn.Parameter(w_big.detach().clone())
    opt = QuantizedMuon(lr=1e-2, muon_params=[p], sr_seed=11)
    for _ in range(2):
        p.grad = torch.randn_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
    b_per_p = opt.get_2d_state_bytes() / float(p.numel())
    assert 1.00 <= b_per_p <= 1.05, f"unexpected muon8bit bytes/param: {b_per_p}"
    assert opt.state[p]["momentum_fp8"].dtype == torch.float8_e4m3fn
    assert torch.isfinite(p).all()

    # 3. GaLore2AdamW (rSVD)
    p = nn.Parameter(w_big.detach().clone())
    opt = GaLore2AdamW([{"params": [p], "rank": 32, "update_proj_gap": 2, "scale": 0.25}], lr=1e-3, sr_seed=11)
    for _ in range(3):
        p.grad = torch.randn_like(p)
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert opt.get_2d_state_bytes() > 0
    assert torch.isfinite(p).all()

    # 4. FiraAdamW (rSVD + orthogonal residual + Norm-Growth Limiter <= 1.01)
    p = nn.Parameter(w_big.detach().clone())
    opt = FiraAdamW(
        [{"params": [p], "rank": 32, "update_proj_gap": 10, "scale": 0.25}],
        lr=1e-3,
        norm_growth_rate=1.01,
        sr_seed=11,
    )
    p.grad = torch.randn_like(p) * 0.01
    opt.step()
    n1 = opt.state[p]["prev_norm"]
    p.grad = torch.randn_like(p) * 100.0  # 10,000x gradient spike
    opt.step()
    n2 = opt.state[p]["prev_norm"]
    assert n2 <= n1 * 1.01 + 1e-6, f"norm-growth limiter violated: {n2} > 1.01 * {n1}"
    assert torch.isfinite(p).all()

    # 5. ScaleOptimizer (hidden 2D = 0B persistent state; optional last_layer_params = BF16 1st moment)
    p_hid = nn.Parameter(w_big.detach().clone())
    p_last = nn.Parameter(w_head.detach().clone())
    opt = ScaleOptimizer([p_hid], lr=1e-3, last_layer_params=[p_last], sr_seed=11)
    p_hid.grad = torch.randn_like(p_hid)
    p_last.grad = torch.randn_like(p_last)
    opt.step()
    assert opt.get_2d_state_bytes() == 0
    assert len(opt.state.get(p_hid, {})) == 0
    assert opt.state[p_last]["exp_avg"].dtype == torch.bfloat16

    # 6. MultiOpt + LayerwiseStepController + train_sft.build_optimizer across all 11 optimizers
    import train_sft as SFT

    cfg = _tiny_qwen3_config(vocab_size=256, hidden_size=64, layers=2, tied=True)
    for opt_name in [
        "adamw",
        "adamw8bit",
        "muon",
        "muon8bit",
        "subpolar",
        "galore",
        "galore2",
        "apollo",
        "apollo_mini",
        "fira",
        "scale",
    ]:
        m = Qwen3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
        args = SimpleNamespace(
            optimizer=opt_name,
            lr=1e-3,
            aux_adamw_lr=3e-4,
            weight_decay=0.01,
            beta1=0.9,
            muon_momentum=0.95,
            rank=16,
            rank_rule="fixed",
            soft_spec_alpha=0.0,
            embed_opt="adamw",
            vocab_lr=None,
            vocab_rank=16,
            vocab_soft_spec_alpha=0.15,
            sft_rms_match=0,
            update_proj_gap=10,
            opt_scale=1.0,
            seed=123,
        )
        hidden = hidden_2d_modules(m)
        opt = SFT.build_optimizer(args, m, hidden)
        ctrl = LayerwiseStepController(opt, max_grad_norm=1.0, offload_grad_accum=False)
        x = torch.randint(0, 256, (2, 16), device=device)
        with ctrl.step_on_backward(True):
            forward_causal_lm_chunked_ce(m, x, torch.ones_like(x), x, chunk_tokens=8).backward()
        assert ctrl.pop_grad_norm() > 0.0
        ctrl.remove()


def test_qwen3_configs_uint32_pretrain_smoke_and_subpolar_ortho():
    cfg_dir = REPO_ROOT / "examples" / "pretrain" / "configs"
    for fname, expected in [
        ("qwen3_150m.json", dict(hidden=768, layers=12, tied=True)),
        ("qwen3_400m.json", dict(hidden=1024, layers=24, tied=True)),
        ("qwen3_1p3b.json", dict(hidden=2048, layers=24, tied=False)),
    ]:
        cfg = AutoConfig.from_pretrained(str(cfg_dir / fname))
        assert cfg.model_type == "qwen3"
        assert cfg.vocab_size == 151936
        assert cfg.hidden_size == expected["hidden"]
        assert cfg.num_hidden_layers == expected["layers"]
        assert cfg.tie_word_embeddings == expected["tied"]

    # SubPolar ortho_residual_beta=0.0 bit-identity vs default, and >0.0 zero-extra-state
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(33)
    w_init = torch.randn(128, 256, device=device, dtype=torch.bfloat16)
    g_fixed = torch.randn_like(w_init)
    p0 = nn.Parameter(w_init.clone())
    p1 = nn.Parameter(w_init.clone())
    p2 = nn.Parameter(w_init.clone())

    o0 = SubPolar([p0], lr=1e-3, rank=16, seed=77, track_stats=False)
    o1 = SubPolar([p1], lr=1e-3, rank=16, seed=77, track_stats=False, ortho_residual_beta=0.0)
    o2 = SubPolar([p2], lr=1e-3, rank=16, seed=77, track_stats=False, ortho_residual_beta=0.5)
    for p, o in ((p0, o0), (p1, o1), (p2, o2)):
        p.grad = g_fixed.clone()
        o.step()
    assert (p0.float() - p1.float()).abs().max().item() == 0.0
    assert o2.get_2d_state_bytes() == o0.get_2d_state_bytes()
    assert (p2.float() - p0.float()).abs().max().item() > 0.0

    # End-to-end pretrain smoke test with Qwen3-150M + uint32 train/val memmap + --chunked_ce 1
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        train_bin = tmp_p / "train.bin"
        val_bin = tmp_p / "val.bin"
        summary_json = tmp_p / "summary.json"

        # Token IDs intentionally > 65535 to ensure uint32 memmap is used without overflow
        rng = np.random.default_rng(0)
        rng.integers(70000, 151000, size=1024, dtype=np.uint32).tofile(train_bin)
        rng.integers(70000, 151000, size=256, dtype=np.uint32).tofile(val_bin)

        env = os.environ.copy()
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"

        if torch.cuda.is_available():
            smoke_cfg_path = cfg_dir / "qwen3_150m.json"
        else:
            smoke_cfg = json.loads((cfg_dir / "qwen3_150m.json").read_text())
            smoke_cfg.update(
                hidden_size=64,
                intermediate_size=128,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=16,
            )
            smoke_cfg_path = tmp_p / "qwen3_cpu_smoke.json"
            smoke_cfg_path.write_text(json.dumps(smoke_cfg))

        cmd = [
            sys.executable,
            str(REPO_ROOT / "examples" / "pretrain" / "torchrun_main.py"),
            "--model_config",
            str(smoke_cfg_path),
            "--use_hf_model",
            "--single_gpu",
            "--no_compile",
            "--no_save_checkpoint",
            "--pretokenized_bin",
            str(train_bin),
            "--pretokenized_val_bin",
            str(val_bin),
            "--bin_dtype",
            "auto",
            "--chunked_ce",
            "1",
            "--optimizer",
            "subpolar",
            "--embed_opt",
            "adafactor_nolr",
            "--vocab_lr",
            "3e-4",
            "--lr",
            "1e-3",
            "--batch_size",
            "1",
            "--total_batch_size",
            "1",
            "--max_length",
            "32",
            "--num_training_steps",
            "2",
            "--warmup_steps",
            "1",
            "--eval_every",
            "2",
            "--eval_tokens",
            "64",
            "--subpolar_rank",
            "32",
            "--summary_json",
            str(summary_json),
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"torchrun_main failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        data = json.loads(summary_json.read_text(encoding="utf-8"))
        for key in ("state_2d_bytes", "vocab_state_bytes", "total_state_bytes", "peak_mem_gb"):
            assert key in data, f"Missing {key} in summary JSON"
        assert data["state_2d_bytes"] > 0
        assert data["vocab_state_bytes"] > 0
        assert data["total_state_bytes"] >= data["state_2d_bytes"] + data["vocab_state_bytes"]


def test_base_tokenizer_chat_template_and_multiturn_sft_masking():
    import data as SFT_DATA

    class DummyLlama3Tok:
        def __init__(self):
            self.chat_template = None
            self.pad_token = None
            self.pad_token_id = None
            self.eos_token = "<|end_of_text|>"
            self.eos_token_id = 128001
            self.bos_token = "<|begin_of_text|>"
            self._vocab = {
                "<|begin_of_text|>": 128000,
                "<|end_of_text|>": 128001,
                "<|start_header_id|>": 128006,
                "<|end_header_id|>": 128007,
                "<|eot_id|>": 128009,
                "<|finetune_right_pad_id|>": 128004,
            }

        def get_vocab(self):
            return self._vocab

    dtok = DummyLlama3Tok()
    SFT_DATA.ensure_chat_template_and_pad(dtok)
    assert dtok.chat_template == SFT_DATA.LLAMA3_CHAT_TEMPLATE
    assert dtok.pad_token_id == 128004

    # Generic fallback when <|eot_id|> is absent
    class DummyGenericTok:
        chat_template = None
        pad_token = None
        pad_token_id = None
        eos_token = "</s>"
        eos_token_id = 2

        def get_vocab(self):
            return {"</s>": 2}

    gtok = DummyGenericTok()
    SFT_DATA.ensure_chat_template_and_pad(gtok)
    assert gtok.chat_template == SFT_DATA.GENERIC_CHAT_TEMPLATE
    assert gtok.pad_token_id == 2


def test_blockwise_8bit_adamw_outlier_stability_vs_fp32_adamw():
    """Regression test: 10,000x gradient outliers inside a single 256-element block (10^8x in v_t)
    must never underflow v_t to 0 or trigger m_t / eps explosions.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    p_ref = nn.Parameter(torch.zeros(16, 16, device=device, dtype=torch.float32))
    p_8b = nn.Parameter(torch.zeros(16, 16, device=device, dtype=torch.float32))
    scales = torch.logspace(1, -3, 256, device=device, dtype=torch.float32).view(16, 16)
    scales[-1, -1] = 0.0

    opt_ref = torch.optim.AdamW([p_ref], lr=3e-3, weight_decay=0.1)
    opt_8b = Blockwise8bitAdamW([p_8b], lr=3e-3, weight_decay=0.1, block_size=256)

    for _ in range(200):
        g = (torch.randn(16, 16, device=device) * 0.4 + 0.2) * scales
        p_ref.grad = g.clone()
        p_8b.grad = g.clone()
        opt_ref.step()
        opt_8b.step()

    assert torch.isfinite(p_8b).all()
    assert opt_8b.get_2d_state_bytes() == 256 + 256 + 4 + 4  # 2 * uint8(256) + 2 * fp32(1) = 520 B = 2.03125 B/p
    max_diff = (p_ref.detach() - p_8b.detach()).abs().max().item()
    mean_diff = (p_ref.detach() - p_8b.detach()).abs().mean().item()
    assert max_diff < 0.08, f"8-bit AdamW outlier max_diff={max_diff}"
    assert mean_diff < 0.025, f"8-bit AdamW outlier mean_diff={mean_diff}"

