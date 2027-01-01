# -*- coding: utf-8 -*-
"""Unit and contract tests for GaLoreAdamW, ApolloAdamW, and pretraining CLI routing."""

from __future__ import annotations

import importlib.util
import io
import math
import os
import sys

import pytest
import torch

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(TESTS_DIR)
PRETRAIN_DIR = os.path.join(REPO_ROOT, "examples", "pretrain")
for _p in (REPO_ROOT, PRETRAIN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from subpolar.baselines import ApolloAdamW, GaLoreAdamW
from subpolar.optim import SubPolar


# ---------------------------------------------------------------------------
# Independent FP64 Reference Implementations (no shared code with module)
# ---------------------------------------------------------------------------

def _ref_galore_steps(
    w_init: torch.Tensor,
    grads: list[torch.Tensor],
    rank: int,
    gap: int,
    scale: float,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    wd: float,
    proj_type: str = "std",
    correct_bias: bool = True,
) -> torch.Tensor:
    w = w_init.clone().to(torch.float64)
    b1, b2 = betas
    P = None
    m_buf = None
    v_buf = None
    step = 0
    for g_in in grads:
        g = g_in.to(torch.float64)
        rows, cols = g.shape
        if proj_type == "std":
            right = rows >= cols
        elif proj_type == "reverse_std":
            right = rows < cols
        elif proj_type == "right":
            right = True
        else:
            right = False

        if P is None or (step % gap == 0):
            U, _, Vh = torch.linalg.svd(g, full_matrices=False)
            P = Vh[:rank, :].clone() if right else U[:, :rank].clone()

        g_proj = (g @ P.T) if right else (P.T @ g)
        if m_buf is None:
            m_buf = torch.zeros_like(g_proj)
            v_buf = torch.zeros_like(g_proj)

        step += 1
        m_buf = b1 * m_buf + (1.0 - b1) * g_proj
        v_buf = b2 * v_buf + (1.0 - b2) * (g_proj * g_proj)
        denom = torch.sqrt(v_buf) + eps
        step_size = lr
        if correct_bias:
            step_size = step_size * math.sqrt(1.0 - b2 ** step) / (1.0 - b1 ** step)
        u_lr = m_buf / denom
        upd = ((u_lr @ P) if right else (P @ u_lr)) * scale
        w = w - step_size * upd
        if wd > 0.0:
            w = w - lr * wd * w
    return w


def _ref_next_seed(seed: int, adv: int = 0xF) -> int:
    gen = torch.Generator().manual_seed(seed)
    return torch.randint(0, torch.iinfo(torch.int64).max, (adv,), generator=gen).tolist()[-1]


def _ref_stable_randn(shape: tuple[int, ...], seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(shape, generator=gen, device="cpu", dtype=torch.float64)


def _ref_apollo_steps(
    w_init: torch.Tensor,
    grads: list[torch.Tensor],
    rank: int,
    gap: int,
    scale: float,
    scale_type: str,
    scale_front: bool,
    disable_nl: bool,
    nl_gamma: float,
    init_seed: int,
    lr: float,
    betas: tuple[float, float],
    eps: float,
    wd: float,
    proj: str = "random",
    correct_bias: bool = True,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    w = w_init.clone().to(torch.float64)
    b1, b2 = betas
    P = None
    P_hist: list[torch.Tensor] = []
    m_buf = None
    v_buf = None
    prev_norm = None
    cur_seed = init_seed
    step = 0
    for g_in in grads:
        g = g_in.to(torch.float64)
        rows, cols = g.shape
        right = rows >= cols
        norm_dim = 0 if rows < cols else 1

        if P is None or (step % gap == 0):
            if proj == "random":
                p_shape = (rank, cols) if right else (rows, rank)
                P = _ref_stable_randn(p_shape, cur_seed) / math.sqrt(rank)
                cur_seed = _ref_next_seed(cur_seed, 0xF)
            else:
                U, _, Vh = torch.linalg.svd(g, full_matrices=False)
                P = Vh[:rank, :].clone() if right else U[:, :rank].clone()
        P_hist.append(P.clone())

        g_proj = (g @ P.T) if right else (P.T @ g)
        if m_buf is None:
            m_buf = torch.zeros_like(g_proj)
            v_buf = torch.zeros_like(g_proj)

        step += 1
        m_buf = b1 * m_buf + (1.0 - b1) * g_proj
        v_buf = b2 * v_buf + (1.0 - b2) * (g_proj * g_proj)
        denom = torch.sqrt(v_buf) + eps
        step_size = lr
        if correct_bias:
            step_size = step_size * math.sqrt(1.0 - b2 ** step) / (1.0 - b1 ** step)
        norm_grad = m_buf / denom

        if scale_type == "channel":
            s = torch.norm(norm_grad, dim=norm_dim) / (torch.norm(g_proj, dim=norm_dim) + 1e-8)
            if norm_dim == 1:
                s = s.unsqueeze(1)
        else:
            s = torch.norm(norm_grad) / (torch.norm(g_proj) + 1e-8)

        scaled = g * s
        if scale_front:
            scaled = scaled * math.sqrt(scale)
        if not disable_nl:
            cur_norm = torch.norm(scaled)
            if prev_norm is not None:
                limiter = max(float(cur_norm / (prev_norm + 1e-8)), nl_gamma) / nl_gamma
                scaled = scaled / limiter
                prev_norm = cur_norm / limiter
            else:
                prev_norm = cur_norm
        if not scale_front:
            scaled = scaled * math.sqrt(scale)

        w = w - step_size * scaled
        if wd > 0.0:
            w = w - lr * wd * w
    return w, P_hist


# ---------------------------------------------------------------------------
# Test 1: GaLore FP64 Exact Identity
# ---------------------------------------------------------------------------

def test_galore_exact_identity_fp64():
    torch.manual_seed(42)
    lr, betas, eps, wd = 1e-2, (0.9, 0.999), 1e-6, 0.1

    for shape in [(16, 12), (12, 16)]:
        w0 = torch.randn(shape, dtype=torch.float64)
        grads = [torch.randn(shape, dtype=torch.float64) for _ in range(5)]

        p = torch.nn.Parameter(w0.clone())
        opt = GaLoreAdamW(
            [{"params": [p], "rank": 4, "update_proj_gap": 2, "scale": 0.25, "proj_type": "std"}],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=wd,
        )
        for g in grads:
            p.grad = g.clone()
            opt.step()

        w_ref = _ref_galore_steps(w0, grads, rank=4, gap=2, scale=0.25, lr=lr, betas=betas, eps=eps, wd=wd)
        diff = (p.detach() - w_ref).abs().max().item()
        assert diff < 1e-12, f"GaLore mismatch on {shape}: {diff}"

        r_full = min(shape)
        p_full = torch.nn.Parameter(w0.clone())
        opt_full = GaLoreAdamW(
            [{"params": [p_full], "rank": r_full, "update_proj_gap": 100, "scale": 1.0, "proj_type": "std"}],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=wd,
        )
        for g in grads:
            p_full.grad = g.clone()
            opt_full.step()

        w_ref_full = _ref_galore_steps(
            w0, grads, rank=r_full, gap=100, scale=1.0, lr=lr, betas=betas, eps=eps, wd=wd
        )
        diff_full = (p_full.detach() - w_ref_full).abs().max().item()
        assert diff_full < 1e-12, f"GaLore full-rank mismatch on {shape}: {diff_full}"


# ---------------------------------------------------------------------------
# Test 2: APOLLO FP64 Exact Identity & Deterministic Projector Refresh
# ---------------------------------------------------------------------------

def test_apollo_exact_identity_fp64():
    torch.manual_seed(123)
    lr, betas, eps, wd = 1e-2, (0.9, 0.999), 1e-6, 0.1

    for shape in [(16, 12), (12, 16)]:
        w0 = torch.randn(shape, dtype=torch.float64)
        grads = [torch.randn(shape, dtype=torch.float64) * (1.0 + 0.8 * i) for i in range(5)]

        p_ch = torch.nn.Parameter(w0.clone())
        opt_ch = ApolloAdamW(
            [{"params": [p_ch], "rank": 4, "update_proj_gap": 2, "scale": 1.0, "scale_type": "channel", "proj": "random"}],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=wd,
            scale_front=False,
            disable_nl=False,
            nl_gamma=1.01,
            seed=7,
        )
        observed_P: list[torch.Tensor] = []
        for g in grads:
            p_ch.grad = g.clone()
            opt_ch.step()
            observed_P.append(opt_ch.state[p_ch]["projector_matrix"].clone())

        w_ref_ch, P_ref = _ref_apollo_steps(
            w0, grads, rank=4, gap=2, scale=1.0, scale_type="channel", scale_front=False,
            disable_nl=False, nl_gamma=1.01, init_seed=8, lr=lr, betas=betas, eps=eps, wd=wd,
        )
        assert (p_ch.detach() - w_ref_ch).abs().max().item() < 1e-12
        for i in range(5):
            assert torch.equal(observed_P[i], P_ref[i])
        assert torch.equal(observed_P[0], observed_P[1])
        assert not torch.equal(observed_P[1], observed_P[2])
        assert torch.equal(observed_P[2], observed_P[3])
        assert not torch.equal(observed_P[3], observed_P[4])

        # APOLLO-Mini: r=1, tensor, scale=128, scale_front=True
        p_ten = torch.nn.Parameter(w0.clone())
        opt_ten = ApolloAdamW(
            [{"params": [p_ten], "rank": 1, "update_proj_gap": 2, "scale": 128.0, "scale_type": "tensor", "proj": "random"}],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=wd,
            scale_front=True,
            disable_nl=False,
            nl_gamma=1.01,
            seed=0,
        )
        for g in grads:
            p_ten.grad = g.clone()
            opt_ten.step()

        w_ref_ten, _ = _ref_apollo_steps(
            w0, grads, rank=1, gap=2, scale=128.0, scale_type="tensor", scale_front=True,
            disable_nl=False, nl_gamma=1.01, init_seed=1, lr=lr, betas=betas, eps=eps, wd=wd,
        )
        assert (p_ten.detach() - w_ref_ten).abs().max().item() < 1e-12

        # disable_nl=True full-rank beta1=beta2=eps=0 Frobenius-normalized gradient identity
        r_full = min(shape)
        g_nz = torch.randn(shape, dtype=torch.float64)
        g_nz = g_nz + torch.where(g_nz >= 0, 0.5, -0.5)
        p_fn = torch.nn.Parameter(w0.clone())
        opt_fn = ApolloAdamW(
            [{"params": [p_fn], "rank": r_full, "update_proj_gap": 100, "scale": 1.0, "scale_type": "tensor", "proj": "svd"}],
            lr=lr,
            betas=(0.0, 0.0),
            eps=0.0,
            weight_decay=0.0,
            scale_front=False,
            disable_nl=True,
        )
        p_fn.grad = g_nz.clone()
        opt_fn.step()

        expected_scale = math.sqrt(shape[0] * shape[1]) / (torch.linalg.vector_norm(g_nz).item() + 1e-8)
        w_expected = w0 - lr * g_nz * expected_scale
        assert (p_fn.detach() - w_expected).abs().max().item() < 1e-12


# ---------------------------------------------------------------------------
# Test 3: Exact 2D State Memory Accounting & torchrun_main Equality
# ---------------------------------------------------------------------------

def _load_torchrun_main():
    spec = importlib.util.spec_from_file_location(
        "torchrun_main_test_ref", os.path.join(PRETRAIN_DIR, "torchrun_main.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_state_memory_exact_accounting():
    trm = _load_torchrun_main()

    # 3a. 7B single-matrix (4096, 11008) exact bytes
    dev_7b = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    p7 = torch.nn.Parameter(torch.empty((4096, 11008), device=dev_7b, dtype=torch.bfloat16).zero_())
    p7.grad = torch.zeros_like(p7)

    if dev_7b.type == "cuda":
        opt_g128 = GaLoreAdamW([{"params": [p7], "rank": 128, "update_proj_gap": 200, "scale": 0.25}], lr=1e-2)
        opt_g128.step()
        assert opt_g128.get_2d_state_bytes() == 13_369_344
        assert trm.compute_state_memory_stats(opt_g128, "adamw", [p7], [])["state_2d_bytes"] == 13_369_344
        del opt_g128

    opt_a128 = ApolloAdamW([{"params": [p7], "rank": 128, "scale_type": "channel", "proj": "random"}], lr=1e-2)
    opt_a128.step()
    assert opt_a128.get_2d_state_bytes() == 13_369_348
    assert trm.compute_state_memory_stats(opt_a128, "adamw", [p7], [])["state_2d_bytes"] == 13_369_348
    del opt_a128

    opt_a1 = ApolloAdamW(
        [{"params": [p7], "rank": 1, "scale": 128.0, "scale_type": "tensor", "proj": "random"}],
        lr=1e-2,
        scale_front=True,
    )
    opt_a1.step()
    assert opt_a1.get_2d_state_bytes() == 104_452
    assert trm.compute_state_memory_stats(opt_a1, "adamw", [p7], [])["state_2d_bytes"] == 104_452
    del opt_a1, p7

    # 3b. 56-matrix compact Transformer shapes on CPU
    shapes_60m = [(512, 512)] * 32 + [(1280, 512)] * 16 + [(512, 1280)] * 8
    params_60m = [torch.nn.Parameter(torch.zeros(s, dtype=torch.bfloat16)) for s in shapes_60m]
    for p in params_60m:
        p.grad = torch.zeros_like(p)

    for rank, expected_mb in [(128, 60.0), (96, 45.0), (40, 18.75)]:
        opt = GaLoreAdamW([{"params": params_60m, "rank": rank, "update_proj_gap": 200}], lr=1e-2)
        opt.step()
        got = opt.get_2d_state_bytes()
        expected_bytes = int(round(expected_mb * 1024 * 1024))
        assert got == expected_bytes, f"GaLore r={rank}: {got} != {expected_bytes}"
        stats = trm.compute_state_memory_stats(opt, "adamw", params_60m, [])
        assert stats["state_2d_bytes"] == got
        assert stats["state_2d_mb"] == round(expected_mb, 4)

    opt_mini = ApolloAdamW(
        [{"params": params_60m, "rank": 1, "scale": 128.0, "scale_type": "tensor", "proj": "random"}],
        lr=1e-2,
        scale_front=True,
    )
    opt_mini.step()
    got_mini = opt_mini.get_2d_state_bytes()
    assert got_mini == 491_520 + 56 * 4
    stats_mini = trm.compute_state_memory_stats(opt_mini, "adamw", params_60m, [])
    assert stats_mini["state_2d_bytes"] == got_mini
    assert stats_mini["state_2d_mb"] == 0.4690


# ---------------------------------------------------------------------------
# Test 4: BF16 WD32 + Stochastic Rounding Restores Weight Decay
# ---------------------------------------------------------------------------

def test_bf16_wd32_sr_restores_decay():
    lr, wd, steps = 3e-3, 0.1, 20
    expected_ratio = (1.0 - lr * wd) ** steps

    for opt_cls, grp_extra in [
        (GaLoreAdamW, {"rank": 16, "update_proj_gap": 200, "scale": 0.25}),
        (ApolloAdamW, {"rank": 16, "update_proj_gap": 200, "scale": 1.0, "scale_type": "channel", "proj": "random"}),
    ]:
        torch.manual_seed(0)
        w0 = torch.full((256, 256), 1.0, dtype=torch.bfloat16)

        p_off = torch.nn.Parameter(w0.clone())
        opt_off = opt_cls([{"params": [p_off], **grp_extra}], lr=lr, weight_decay=wd, wd_in_fp32=False, stochastic_rounding=False)
        for _ in range(steps):
            p_off.grad = torch.zeros_like(p_off)
            opt_off.step()
        changed_frac = (p_off.detach() != w0).float().mean().item()
        assert changed_frac == 0.0, f"{opt_cls.__name__} wd_in_fp32=False unexpectedly changed {changed_frac}"

        p_sr = torch.nn.Parameter(w0.clone())
        opt_sr = opt_cls([{"params": [p_sr], **grp_extra}], lr=lr, weight_decay=wd, wd_in_fp32=True, stochastic_rounding=True, sr_seed=1234)
        for _ in range(steps):
            p_sr.grad = torch.zeros_like(p_sr)
            opt_sr.step()
        mean_ratio = p_sr.detach().float().mean().item() / w0.float().mean().item()
        assert abs(mean_ratio - expected_ratio) < 5e-4, (
            f"{opt_cls.__name__} WD32+SR mean ratio {mean_ratio:.6f} vs expected {expected_ratio:.6f}"
        )


# ---------------------------------------------------------------------------
# Test 5: Eager Invalid Configuration Refusals & Sparse Grad Refusal
# ---------------------------------------------------------------------------

def test_invalid_config_refusals():
    p2d = torch.nn.Parameter(torch.randn(8, 12))
    p1d = torch.nn.Parameter(torch.randn(8))
    p3d = torch.nn.Parameter(torch.randn(2, 4, 4))

    for opt_cls in (GaLoreAdamW, ApolloAdamW):
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4}], lr=-1e-3)
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4}], betas=(-0.1, 0.999))
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4}], betas=(1.0, 0.999))
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4}], betas=(0.9, 1.0))
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4}], eps=-1e-6)
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4}], weight_decay=-0.1)
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 0}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": -2}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4, "update_proj_gap": 0}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4, "scale": 0.0}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4, "scale": -0.5}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 4, "proj_type": "bogus"}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p1d], "rank": 4}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p3d], "rank": 2}])
        with pytest.raises(ValueError):
            opt_cls([{"params": [p2d], "rank": 9}])

        p_sp = torch.nn.Parameter(torch.randn(8, 12))
        opt = opt_cls([{"params": [p_sp], "rank": 4}])
        idx = torch.tensor([[0, 1], [1, 2]])
        val = torch.tensor([1.0, -1.0])
        p_sp.grad = torch.sparse_coo_tensor(idx, val, (8, 12))
        with pytest.raises(RuntimeError):
            opt.step()

    with pytest.raises(ValueError):
        ApolloAdamW([{"params": [p2d], "rank": 4, "scale_type": "invalid"}])
    with pytest.raises(ValueError):
        ApolloAdamW([{"params": [p2d], "rank": 4, "proj": "invalid"}])
    with pytest.raises(ValueError):
        ApolloAdamW([{"params": [p2d], "rank": 4}], nl_gamma=1.0)
    with pytest.raises(ValueError):
        ApolloAdamW([{"params": [p2d], "rank": 4}], nl_gamma=0.95)


# ---------------------------------------------------------------------------
# Test 6: torchrun_main CLI Routing, Param-Group Parity & Picklable State Dict
# ---------------------------------------------------------------------------

def test_torchrun_main_cli_routing_and_state_bytes():
    import torch.nn as nn

    tm = _load_torchrun_main()

    class MiniBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(64, 64, bias=False)
            self.mlp = nn.Module()
            self.mlp.up_proj = nn.Linear(64, 128, bias=False)
            self.mlp.down_proj = nn.Linear(128, 64, bias=False)

    class TinyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = nn.Embedding(32, 64)
            self.layers = nn.ModuleList([MiniBlock()])
            self.norm = nn.LayerNorm(64)
            self.lm_head = nn.Linear(64, 32, bias=False)

    base_cli = [
        "--model_config", os.path.join(PRETRAIN_DIR, "configs", "llama_60m.json"),
        "--batch_size", "2", "--total_batch_size", "2", "--lr", "1e-2", "--weight_decay", "0.1",
    ]

    for opt_name, extra, expected_cls in [
        ("galore", ["--galore_rank", "16", "--galore_scale", "0.25"], GaLoreAdamW),
        ("apollo", ["--apollo_rank", "16", "--apollo_scale", "1.0", "--apollo_seed", "0"], ApolloAdamW),
        ("apollo_mini", [], ApolloAdamW),
        ("subpolar", ["--subpolar_rank", "16", "--subpolar_rank_rule", "fixed", "--subpolar_bf16_state", "1"], SubPolar),
    ]:
        torch.manual_seed(7)
        model = TinyLM()
        hidden_2d = [m.weight for _, m in tm._get_hidden_2d_linear_modules(model)]
        trainable = [p for p in model.parameters() if p.requires_grad]
        args = tm.parse_args(base_cli + ["--optimizer", opt_name] + extra)
        opt = tm.build_optimizer(model, None, hidden_2d, trainable, args)
        assert isinstance(opt, expected_cls)

        if opt_name in ("galore", "apollo", "apollo_mini"):
            # groups[0] = auxiliary vocab/1D params, groups[1] = low-rank hidden 2D Linear weights
            assert len(opt.param_groups) == 2
            assert "rank" not in opt.param_groups[0]
            assert "rank" in opt.param_groups[1]
            assert len(opt.param_groups[1]["params"]) == len(hidden_2d)
            if opt_name == "apollo_mini":
                assert opt.param_groups[1]["rank"] == 1
                assert opt.param_groups[1]["scale"] == 128.0
                assert opt.param_groups[1]["scale_type"] == "tensor"
                assert opt.scale_front is True

        if opt_name == "subpolar":
            if not torch.cuda.is_available():
                continue
            model = model.to(device="cuda", dtype=torch.bfloat16)
            hidden_2d = [m.weight for _, m in tm._get_hidden_2d_linear_modules(model)]
            trainable = [p for p in model.parameters() if p.requires_grad]
            opt = tm.build_optimizer(model, None, hidden_2d, trainable, args)

        for p in trainable:
            p.grad = torch.randn_like(p) * 0.01
        opt.step()

        mem = tm.compute_state_memory_stats(opt, opt_name, hidden_2d, [])
        assert mem["state_2d_bytes"] == opt.get_2d_state_bytes()
        assert mem["state_2d_bytes"] > 0

        buf = io.BytesIO()
        torch.save(opt.state_dict(), buf)
        assert buf.tell() > 0
