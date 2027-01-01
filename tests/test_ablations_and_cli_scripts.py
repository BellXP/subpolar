"""Unit tests for SubPolar subspace-tracking ablation flags and CLI script hygiene."""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "examples" / "sft") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "examples" / "sft"))

from subpolar.optim import SubPolar

MIGRATED_SCRIPTS = [
    "eval/eval_community_suite.py",
    "benchmarks/bench_systems_matrix.py",
    "benchmarks/bench_vllm_rollout_tax.py",
    "benchmarks/probes/run_spectrum_drift_probes.py",
    "benchmarks/probes/probe_ckpt_spectrum.py",
    "scripts/data/prepare_community_datasets.py",
    "scripts/data/format_sft_community_jsonl.py",
    "scripts/data/tokenize_fineweb_qwen3.py",
]


def _make_params(dtype: torch.dtype, device: str) -> list[torch.nn.Parameter]:
    torch.manual_seed(123)
    shapes = [(128, 256), (256, 128), (192, 192)]
    return [torch.nn.Parameter(torch.randn(s, device=device, dtype=dtype) * 0.02) for s in shapes]


def _run_steps(params: list[torch.nn.Parameter], **opt_kwargs) -> tuple[list[torch.Tensor], dict]:
    opt = SubPolar(
        [{"params": params, "use_subpolar": True, "lr": 1e-2}],
        rank=32,
        seed=1337,
        **opt_kwargs,
    )
    gen = torch.Generator(device=params[0].device).manual_seed(999)
    for _ in range(6):
        for p in params:
            p.grad = torch.randn(p.shape, device=p.device, dtype=p.dtype, generator=gen) * 0.05
        opt.step()
        opt.zero_grad(set_to_none=True)
    snap_params = [p.detach().clone() for p in params]
    snap_state = {
        idx: {k: (v.detach().clone() if torch.is_tensor(v) else v) for k, v in st.items()}
        for idx, st in enumerate(opt.state.values())
    }
    return snap_params, snap_state


@pytest.mark.parametrize("device", ["cuda" if torch.cuda.is_available() else "cpu"])
def test_default_flags_bit_identical(device: str):
    p_implicit = _make_params(torch.bfloat16, device)
    p_explicit = _make_params(torch.bfloat16, device)
    out_imp, st_imp = _run_steps(p_implicit)
    out_exp, st_exp = _run_steps(
        p_explicit,
        enable_ns1_realign=True,
        subspace_update_interval=1,
        enable_subspace_transport=True,
    )
    for a, b in zip(out_imp, out_exp):
        assert torch.equal(a, b), "Implicit default and explicit default flags must be bit-identical."
    assert len(st_imp) == len(st_exp)
    for idx in st_imp:
        assert set(st_imp[idx].keys()) == set(st_exp[idx].keys())
        for k in st_imp[idx]:
            va, vb = st_imp[idx][k], st_exp[idx][k]
            if torch.is_tensor(va):
                assert torch.equal(va, vb), f"State tensor mismatch for key {k!r}"
            else:
                assert va == vb


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(enable_ns1_realign=False, subspace_update_interval=1, enable_subspace_transport=True),
        dict(enable_ns1_realign=True, subspace_update_interval=3, enable_subspace_transport=False),
        dict(enable_ns1_realign=True, subspace_update_interval=3, enable_subspace_transport=True),
    ],
)
def test_ablation_flags_finite_and_no_full_matrix_state(kwargs: dict):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = _make_params(torch.bfloat16, device)
    out_params, state_map = _run_steps(params, **kwargs)
    for p in out_params:
        assert torch.isfinite(p).all(), f"Non-finite parameter update for {kwargs}"
    for p, st in zip(out_params, state_map.values()):
        m, n = p.shape
        for k, v in st.items():
            if torch.is_tensor(v):
                assert torch.isfinite(v).all(), f"Non-finite state {k!r} for {kwargs}"
                assert v.numel() < m * n, f"State tensor {k!r} allocated O(mn) elements: {v.shape}"


def test_subspace_update_interval_validation():
    p = torch.nn.Parameter(torch.randn(16, 16))
    with pytest.raises(ValueError):
        SubPolar([p], rank=8, subspace_update_interval=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for allocator delta check")
def test_no_omn_fp32_buffer_on_large_matrix():
    m, n, r = 4096, 8192, 64
    ref_omn_fp32 = m * n * 4  # 128 MiB
    for kwargs in (
        dict(enable_ns1_realign=True, subspace_update_interval=1, enable_subspace_transport=True),
        dict(enable_ns1_realign=False, subspace_update_interval=1, enable_subspace_transport=True),
        dict(enable_ns1_realign=True, subspace_update_interval=3, enable_subspace_transport=False),
    ):
        w = torch.nn.Parameter(torch.randn(m, n, device="cuda", dtype=torch.bfloat16) * 0.01)
        opt = SubPolar([{"params": [w], "use_subpolar": True, "lr": 1e-2}], rank=r, seed=1337, **kwargs)
        for _ in range(4):
            g = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
            g.normal_(std=0.01)
            w.grad = g
            del g
            torch.cuda.synchronize()
            step_base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            opt.step()
            torch.cuda.synchronize()
            peak_delta = torch.cuda.max_memory_allocated() - step_base
            assert peak_delta < ref_omn_fp32 // 4, f"Peak delta {peak_delta} B too large for {kwargs}"
            opt.zero_grad(set_to_none=True)
        del opt, w
        torch.cuda.empty_cache()


@pytest.mark.parametrize("rel_path", MIGRATED_SCRIPTS)
def test_migrated_script_ast_and_clean_help(rel_path: str):
    script = REPO_ROOT / rel_path
    assert script.is_file(), f"Missing migrated script: {script}"
    src = script.read_text(encoding="utf-8")
    ast.parse(src, filename=str(script))

    clean_env = os.environ.copy()
    clean_env.pop("HF_HUB_OFFLINE", None)
    clean_env.pop("TRANSFORMERS_OFFLINE", None)
    clean_env.pop("HF_DATASETS_OFFLINE", None)
    clean_env.pop("SUBPOLAR_DATA_DIR", None)
    clean_env.pop("SUBPOLAR_MODEL_ROOT", None)
    clean_env.pop("SUBPOLAR_FINEWEB_BIN", None)
    clean_env.pop("SUBPOLAR_DAPO_JSONL", None)
    clean_env.pop("SUBPOLAR_MATH_DATA_DIR", None)

    proc = subprocess.run(
        [sys.executable, str(script), "--help"],
        env=clean_env,
        cwd=tempfile.gettempdir(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{rel_path} --help failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()


def test_probe_ckpt_dynamic_step_parsing():
    spec = importlib.util.spec_from_file_location(
        "probe_ckpt_spectrum", REPO_ROOT / "benchmarks" / "probes" / "probe_ckpt_spectrum.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert mod._parse_step_from_label("fw_adamw_fp32@16000", 6000) == 16000
    assert mod._parse_step_from_label("adamw_fp32@40000", 6000) == 40000
    assert mod._parse_step_from_label("model_final", 6000) == 6000
    assert mod._parse_step_from_label("model@custom", 8000) == 8000


def test_no_synthetic_merge_kl_drift_in_vllm_bench():
    src = (REPO_ROOT / "benchmarks" / "bench_vllm_rollout_tax.py").read_text(encoding="utf-8")
    assert "measure_merge_kl_drift" not in src
    assert "std=0.015" not in src


def test_sft_data_respects_subpolar_data_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import data as sft_data

    sft_dir = tmp_path / "tulu-3-sft-mixture"
    sft_dir.mkdir(parents=True)
    row = {"id": "sample_1", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    (sft_dir / "standardized_sft.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    monkeypatch.setenv("SUBPOLAR_DATA_DIR", str(tmp_path))
    loaded = sft_data.load_standardized_sft("tulu3", n=10)
    assert len(loaded) == 1
    assert loaded[0]["id"] == "sample_1"
