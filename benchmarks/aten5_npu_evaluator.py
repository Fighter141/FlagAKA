"""Rigorous NPU Evaluator & Referee Harness for the 5 PyTorch ATen Operators.

Runs inside the Ascend CANN 9.0 / Python 3.11 / Torch 2.10 / Triton 3.5.1 runtime on an
assigned physical NPU (`ASCEND_RT_VISIBLE_DEVICES=<slot>`) with `PYTHONPATH` pointing to
an isolated candidate `FlagGems/src` tree.

Operators tested:
  1. `aten.broadcast_to`
  2. `aten.split_with_sizes`
  3. `aten.narrow` (`narrow` + `narrow.Tensor`)
  4. `aten.broadcast_tensors`
  5. `aten.__and__` (`__and__.Tensor` + `__and__.Scalar`)
"""

from __future__ import annotations

import argparse
import functools
import json
import math
import statistics
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Callable, Dict, List, Sequence, Tuple

import torch
import torch_npu  # noqa: F401
import flag_gems


REQUIRED_ATEN_KEYS: Dict[str, Tuple[str, ...]] = {
    "aten.broadcast_to": ("broadcast_to",),
    "aten.split_with_sizes": ("split_with_sizes",),
    "aten.narrow": ("narrow", "narrow.Tensor"),
    "aten.broadcast_tensors": ("broadcast_tensors",),
    "aten.__and__": ("__and__.Tensor", "__and__.Scalar"),
}


def _geomean(vals: Sequence[float]) -> float:
    clean = [v for v in vals if v > 0 and math.isfinite(v)]
    if not clean:
        return 0.0
    return math.exp(sum(math.log(v) for v in clean) / len(clean))


def _tol_for(dtype: torch.dtype) -> Tuple[float, float]:
    if dtype == torch.float16:
        return 1e-2, 1e-2
    if dtype == torch.bfloat16:
        return 2e-2, 2e-2
    return 1e-5, 1e-5


def _assert_close_cpu(actual_npu: torch.Tensor, ref_cpu: torch.Tensor, label: str) -> None:
    act = actual_npu.detach().cpu()
    if act.dtype != ref_cpu.dtype:
        raise AssertionError(f"[{label}] dtype mismatch: got {act.dtype}, expected {ref_cpu.dtype}")
    if tuple(act.shape) != tuple(ref_cpu.shape):
        raise AssertionError(f"[{label}] shape mismatch: got {tuple(act.shape)}, expected {tuple(ref_cpu.shape)}")
    if act.numel() == 0:
        return
    if act.dtype == torch.bool or not act.dtype.is_floating_point:
        if not torch.equal(act, ref_cpu):
            diff_idx = (act != ref_cpu).nonzero(as_tuple=False)[0].tolist()
            raise AssertionError(
                f"[{label}] exact mismatch at {diff_idx}: got {act[tuple(diff_idx)].item()} vs ref {ref_cpu[tuple(diff_idx)].item()}"
            )
    else:
        atol, rtol = _tol_for(act.dtype)
        if not torch.allclose(act.float(), ref_cpu.float(), atol=atol, rtol=rtol):
            max_err = float((act.float() - ref_cpu.float()).abs().max().item())
            raise AssertionError(f"[{label}] max abs diff {max_err:.6g} exceeds tol (atol={atol}, rtol={rtol})")


def _assert_view_contract(
    out_npu: torch.Tensor,
    inp_npu: torch.Tensor,
    ref_out_cpu: torch.Tensor,
    ref_inp_cpu: torch.Tensor,
    label: str,
) -> None:
    if tuple(out_npu.shape) != tuple(ref_out_cpu.shape):
        raise AssertionError(f"[{label}] shape mismatch: {tuple(out_npu.shape)} vs {tuple(ref_out_cpu.shape)}")
    if tuple(out_npu.stride()) != tuple(ref_out_cpu.stride()):
        raise AssertionError(f"[{label}] stride mismatch: {tuple(out_npu.stride())} vs {tuple(ref_out_cpu.stride())}")
    if int(out_npu.storage_offset()) != int(ref_out_cpu.storage_offset()):
        raise AssertionError(
            f"[{label}] storage_offset mismatch: {out_npu.storage_offset()} vs {ref_out_cpu.storage_offset()}"
        )
    if inp_npu.untyped_storage().nbytes() > 0:
        if out_npu.untyped_storage().data_ptr() != inp_npu.untyped_storage().data_ptr():
            raise AssertionError(
                f"[{label}] ZERO-COPY VIEW VIOLATION: output does not alias input untyped_storage().data_ptr()!"
            )
    _assert_close_cpu(out_npu, ref_out_cpu, label)


class InterceptionTracker:
    """Patches `flag_gems._FULL_CONFIG`, `FULL_CONFIG_BY_FUNC`, & module globals to prove real `use_gems()` interception."""

    def __init__(self, target_keys: Sequence[str]) -> None:
        self.target_keys = set(target_keys)
        self.counts: Dict[str, int] = {k: 0 for k in target_keys}
        self.found_in_full_config: Dict[str, bool] = {k: False for k in target_keys}
        self.include_func_names: List[str] = []
        self._orig_full_config = None
        self._orig_by_func = None
        self._orig_attrs: Dict[str, Any] = {}

    def __enter__(self) -> "InterceptionTracker":
        self._orig_full_config = getattr(flag_gems, "_FULL_CONFIG", ())
        self._orig_by_func = getattr(flag_gems, "FULL_CONFIG_BY_FUNC", None)
        new_cfg = []
        new_by_func: Dict[str, List[Any]] = {}
        wrapped_by_fn: Dict[Tuple[int, str], Callable[..., Any]] = {}
        seen_inc: set[str] = set()

        def make_wrapper(key: str, fn: Callable[..., Any]) -> Callable[..., Any]:
            cache_k = (id(fn), key)
            if cache_k in wrapped_by_fn:
                return wrapped_by_fn[cache_k]

            @functools.wraps(fn)
            def _wrapped(*args: Any, **kwargs: Any) -> Any:
                self.counts[key] = self.counts.get(key, 0) + 1
                return fn(*args, **kwargs)

            wrapped_by_fn[cache_k] = _wrapped
            return _wrapped

        for item in self._orig_full_config:
            key = item[0]
            if key in self.target_keys:
                self.found_in_full_config[key] = True
                orig_fn = item[1]
                fn_name = getattr(orig_fn, "__name__", None)
                if fn_name and fn_name not in seen_inc:
                    seen_inc.add(fn_name)
                    self.include_func_names.append(fn_name)
                live_fn = getattr(flag_gems, fn_name, orig_fn) if fn_name else orig_fn
                w_fn = make_wrapper(key, live_fn)
                if fn_name and hasattr(flag_gems, fn_name):
                    self._orig_attrs.setdefault(fn_name, getattr(flag_gems, fn_name))
                    setattr(flag_gems, fn_name, w_fn)

                rest = list(item[2:])
                if len(rest) >= 2 and rest[1]:
                    new_extra = []
                    for spec in rest[1]:
                        if isinstance(spec, tuple) and len(spec) == 2 and callable(spec[1]) and spec[1] is not torch.library.fallthrough_kernel:
                            new_extra.append((spec[0], make_wrapper(key, spec[1])))
                        else:
                            new_extra.append(spec)
                    rest[1] = tuple(new_extra)
                new_item = (key, w_fn, *rest)
                new_cfg.append(new_item)
                if fn_name:
                    new_by_func.setdefault(fn_name, []).append(new_item)
            else:
                new_cfg.append(item)
                fn_name = getattr(item[1], "__name__", None)
                if fn_name:
                    new_by_func.setdefault(fn_name, []).append(item)

        flag_gems._FULL_CONFIG = tuple(new_cfg)
        if self._orig_by_func is not None:
            flag_gems.FULL_CONFIG_BY_FUNC = new_by_func
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._orig_full_config is not None:
            flag_gems._FULL_CONFIG = self._orig_full_config
        if self._orig_by_func is not None:
            flag_gems.FULL_CONFIG_BY_FUNC = self._orig_by_func
        for k, v in self._orig_attrs.items():
            setattr(flag_gems, k, v)

    def gems_context(self) -> Any:
        if not self.include_func_names:
            raise RuntimeError(
                f"Target ATen keys {sorted(self.target_keys)} not registered in flag_gems._FULL_CONFIG"
            )
        return flag_gems.use_gems(include=list(self.include_func_names))


def _make_base(shape: Sequence[int], dtype: torch.dtype, seed: int = 42) -> Tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed)
    if dtype == torch.bool:
        cpu = torch.randint(0, 2, tuple(shape), generator=g, dtype=torch.int32).to(torch.bool)
    elif dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        low, high = (0, 250) if dtype == torch.uint8 else (-100, 100)
        cpu = torch.randint(low, high, tuple(shape), generator=g, dtype=torch.int64).to(dtype)
    else:
        cpu = torch.randn(tuple(shape), generator=g, dtype=torch.float32).to(dtype)
    return cpu.to("npu"), cpu


# ---------------------------------------------------------------------------
# Per-Operator Functional, Aliasing, Autograd & Error Suites
# ---------------------------------------------------------------------------

def _test_broadcast_to(split: str, tracker: InterceptionTracker) -> Dict[str, Any]:
    cases_passed = 0
    total_cases = 0
    mode_hits = {"eager": 0, "no_grad": 0, "inference_mode": 0, "autograd": 0}

    if split == "dev":
        view_specs = [
            ("lead_1d", (16,), (8, 16), torch.float32, "contig"),
            ("keep_neg1", (4, 1, 32), (2, -1, 8, 32), torch.float16, "contig"),
            ("transposed_slice", (16, 8), (3, 8, 5), torch.float16, "t_col1"),
            ("scalar_0d", (), (4, 7), torch.bfloat16, "contig"),
            ("zero_dim", (0, 1, 8), (2, 0, 5, 8), torch.float32, "contig"),
        ]
        grad_specs = [
            ("grad_fp32_4d", (1, 16, 1, 32), (4, 16, 8, 32), torch.float32, False),
            ("grad_fp16_lead", (24, 1), (5, 24, 19), torch.float16, True),
        ]
    else:
        view_specs = [
            ("hold_prime_bf16", (1, 97, 1), (5, 3, 97, 41), torch.bfloat16, "contig"),
            ("hold_neg1_prime", (31, 1, 127), (7, -1, 19, 127), torch.float16, "contig"),
            ("hold_strided_offset", (6, 26, 4), (2, 5, 13, 29), torch.float32, "sliced_offset"),
            ("hold_zero_prime", (0, 1, 17), (3, 0, 9, 17), torch.float32, "contig"),
            ("hold_scalar_3d", (), (3, 11, 13), torch.float32, "contig"),
        ]
        grad_specs = [
            ("hold_grad_prime_fp32", (1, 63, 1, 129), (3, 63, 11, 129), torch.float32, True),
            ("hold_grad_bf16_scalar", (), (17, 23), torch.bfloat16, False),
            ("hold_grad_zero", (0, 1, 13), (2, 0, 7, 13), torch.float32, False),
        ]

    with tracker.gems_context():
        for idx, (name, in_shape, tgt_shape, dt, layout) in enumerate(view_specs):
            total_cases += 1
            x_npu, x_cpu = _make_base(in_shape, dt, seed=100 + idx)
            if layout == "t_col1":
                x_npu = x_npu.t()[:, :1]
                x_cpu = x_cpu.t()[:, :1]
            elif layout == "sliced_offset":
                x_npu = x_npu[1:, ::2, 1:2]
                x_cpu = x_cpu[1:, ::2, 1:2]

            before = tracker.counts["broadcast_to"]
            y_npu = torch.broadcast_to(x_npu, tgt_shape)
            mode_hits["eager"] += tracker.counts["broadcast_to"] - before
            ref_cpu = torch.broadcast_to(x_cpu, tgt_shape)
            _assert_view_contract(y_npu, x_npu, ref_cpu, x_cpu, name)
            cases_passed += 1

        # Check no_grad & inference_mode interception
        x0_npu, _ = _make_base((8,), torch.float32, seed=9)
        b0 = tracker.counts["broadcast_to"]
        with torch.no_grad():
            _ = x0_npu.broadcast_to((3, 8))
        mode_hits["no_grad"] += tracker.counts["broadcast_to"] - b0

        b1 = tracker.counts["broadcast_to"]
        with torch.inference_mode():
            _ = torch.broadcast_to(x0_npu, (3, 8))
        mode_hits["inference_mode"] += tracker.counts["broadcast_to"] - b1

        # Differentiable forward + backward
        for idx, (name, in_shape, tgt_shape, dt, noncontig_grad) in enumerate(grad_specs):
            total_cases += 1
            x_npu, x_cpu = _make_base(in_shape, dt, seed=200 + idx)
            x_npu = x_npu.detach().requires_grad_(True)
            x_cpu = x_cpu.detach().requires_grad_(True)

            b_g = tracker.counts["broadcast_to"]
            y_npu = torch.broadcast_to(x_npu, tgt_shape)
            mode_hits["autograd"] += tracker.counts["broadcast_to"] - b_g
            y_cpu = torch.broadcast_to(x_cpu, tgt_shape)
            _assert_view_contract(y_npu, x_npu, y_cpu, x_cpu, f"{name}_fwd")

            g_npu, g_cpu = _make_base(y_cpu.shape, dt, seed=300 + idx)
            if noncontig_grad and g_npu.dim() >= 2 and g_npu.numel() > 0:
                perm = list(range(g_npu.dim()))
                perm[-1], perm[-2] = perm[-2], perm[-1]
                g_src_npu, g_src_cpu = _make_base(tuple(y_cpu.shape[p] for p in perm), dt, seed=350 + idx)
                g_npu = g_src_npu.permute(*perm)
                g_cpu = g_src_cpu.permute(*perm)

            y_npu.backward(g_npu)
            y_cpu.backward(g_cpu)
            _assert_close_cpu(x_npu.grad, x_cpu.grad, f"{name}_bwd")
            cases_passed += 1

        # Error contract
        total_cases += 1
        bad_npu, _ = _make_base((4, 5), torch.float32)
        raised = False
        try:
            _ = torch.broadcast_to(bad_npu, (4, 6))
        except RuntimeError:
            raised = True
        if not raised:
            raise AssertionError("[error_contract] incompatible shape (4,5)->(4,6) did not raise RuntimeError")
        cases_passed += 1

    return {"cases_passed": cases_passed, "total_cases": total_cases, "mode_hits": mode_hits}


def _test_split_with_sizes(split: str, tracker: InterceptionTracker) -> Dict[str, Any]:
    cases_passed = 0
    total_cases = 0
    mode_hits = {"eager": 0, "no_grad": 0, "inference_mode": 0, "autograd": 0}

    if split == "dev":
        view_specs = [
            ("split_dim0", (14, 32), [4, 7, 3], 0, torch.float32, "contig"),
            ("split_zero_seg", (8, 25, 16), [5, 0, 12, 8], 1, torch.float16, "contig"),
            ("split_neg_dim", (6, 12, 20), [7, 13], -1, torch.bfloat16, "contig"),
            ("split_transposed", (20, 12), [6, 9, 5], 1, torch.float32, "t"),
        ]
        grad_specs = [
            ("grad_full_3seg", (16, 64, 128), [3, 5, 8], 0, torch.float32, None),
            ("grad_unused_mid", (8, 18, 32), [5, 6, 7], 1, torch.float16, [0, 2]),
        ]
    else:
        view_specs = [
            ("hold_multi_zero_prime", (7, 103, 41), [0, 31, 0, 72, 0], -2, torch.bfloat16, "contig"),
            ("hold_sliced_4d", (5, 10, 19, 12), [3, 8, 6], 2, torch.float16, "sliced4d"),
            ("hold_10seg", (53, 129), [5, 6, 4, 7, 5, 3, 8, 5, 6, 4], 0, torch.float32, "contig"),
        ]
        grad_specs = [
            ("hold_grad_10seg", (53, 129), [5, 6, 4, 7, 5, 3, 8, 5, 6, 4], 0, torch.float32, None),
            ("hold_grad_zero_unused", (6, 47, 33), [0, 15, 19, 13], 1, torch.bfloat16, [1, 3]),
        ]

    with tracker.gems_context():
        for idx, (name, in_shape, sizes, dim, dt, layout) in enumerate(view_specs):
            total_cases += 1
            x_npu, x_cpu = _make_base(in_shape, dt, seed=400 + idx)
            if layout == "t":
                x_npu = x_npu.t()
                x_cpu = x_cpu.t()
            elif layout == "sliced4d":
                x_npu = x_npu[1:, ::2, 1:-1, 1:]
                x_cpu = x_cpu[1:, ::2, 1:-1, 1:]

            b = tracker.counts["split_with_sizes"]
            outs_npu = torch.split_with_sizes(x_npu, sizes, dim)
            mode_hits["eager"] += tracker.counts["split_with_sizes"] - b
            outs_cpu = torch.split_with_sizes(x_cpu, sizes, dim)
            if len(outs_npu) != len(outs_cpu):
                raise AssertionError(f"[{name}] piece count mismatch: {len(outs_npu)} vs {len(outs_cpu)}")
            for p_i, (on, oc) in enumerate(zip(outs_npu, outs_cpu)):
                _assert_view_contract(on, x_npu, oc, x_cpu, f"{name}_p{p_i}")
            cases_passed += 1

        x0_npu, _ = _make_base((10, 8), torch.float32)
        b0 = tracker.counts["split_with_sizes"]
        with torch.no_grad():
            _ = torch.split(x0_npu, [4, 6], dim=0)
        mode_hits["no_grad"] += tracker.counts["split_with_sizes"] - b0

        b1 = tracker.counts["split_with_sizes"]
        with torch.inference_mode():
            _ = torch.split_with_sizes(x0_npu, [4, 6], 0)
        mode_hits["inference_mode"] += tracker.counts["split_with_sizes"] - b1

        for idx, (name, in_shape, sizes, dim, dt, active_indices) in enumerate(grad_specs):
            total_cases += 1
            x_npu, x_cpu = _make_base(in_shape, dt, seed=500 + idx)
            x_npu = x_npu.detach().requires_grad_(True)
            x_cpu = x_cpu.detach().requires_grad_(True)

            bg = tracker.counts["split_with_sizes"]
            outs_npu = torch.split_with_sizes(x_npu, sizes, dim)
            mode_hits["autograd"] += tracker.counts["split_with_sizes"] - bg
            outs_cpu = torch.split_with_sizes(x_cpu, sizes, dim)
            for p_i, (on, oc) in enumerate(zip(outs_npu, outs_cpu)):
                _assert_view_contract(on, x_npu, oc, x_cpu, f"{name}_fwd_p{p_i}")

            use_idx = active_indices if active_indices is not None else list(range(len(sizes)))
            loss_npu = None
            loss_cpu = None
            for p_i in use_idx:
                w_npu, w_cpu = _make_base(outs_cpu[p_i].shape, dt, seed=550 + idx * 20 + p_i)
                term_n = (outs_npu[p_i] * w_npu).sum()
                term_c = (outs_cpu[p_i] * w_cpu).sum()
                loss_npu = term_n if loss_npu is None else (loss_npu + term_n)
                loss_cpu = term_c if loss_cpu is None else (loss_cpu + term_c)
            assert loss_npu is not None and loss_cpu is not None
            loss_npu.backward()
            loss_cpu.backward()
            _assert_close_cpu(x_npu.grad, x_cpu.grad, f"{name}_bwd")
            cases_passed += 1

        total_cases += 1
        bad_npu, _ = _make_base((10, 4), torch.float32)
        raised = False
        try:
            _ = torch.split_with_sizes(bad_npu, [3, 4], 0)
        except RuntimeError:
            raised = True
        if not raised:
            raise AssertionError("[error_contract] mismatched split sizes sum did not raise RuntimeError")
        cases_passed += 1

    return {"cases_passed": cases_passed, "total_cases": total_cases, "mode_hits": mode_hits}


def _test_narrow(split: str, tracker: InterceptionTracker) -> Dict[str, Any]:
    cases_passed = 0
    total_cases = 0
    mode_hits = {"eager": 0, "no_grad": 0, "inference_mode": 0, "autograd": 0, "tensor_start": 0}

    if split == "dev":
        view_specs = [
            ("narrow_basic", (16, 32), 0, 3, 7, torch.float32, "contig", False),
            ("narrow_neg", (8, 24, 16), -2, -10, 6, torch.float16, "contig", False),
            ("narrow_zero_end", (8, 12), 1, 12, 0, torch.bfloat16, "contig", False),
            ("narrow_tensor_start", (10, 20), 1, 5, 9, torch.float32, "contig", True),
            ("narrow_transposed", (20, 14), 1, 4, 11, torch.float32, "t", False),
        ]
        grad_specs = [
            ("grad_mid_fp32", (12, 48, 64), 1, 10, 21, torch.float32, False),
            ("grad_neg_fp16", (6, 30, 16), -2, -12, 8, torch.float16, True),
        ]
    else:
        view_specs = [
            ("hold_prime_tail", (13, 97, 43), -1, -19, 19, torch.bfloat16, "contig", False),
            ("hold_tensor_neg", (7, 31, 29), 1, -15, 11, torch.float16, "contig", True),
            ("hold_sliced_offset", (9, 22, 15), 1, 2, 7, torch.float32, "sliced", False),
        ]
        grad_specs = [
            ("hold_grad_tensor_neg", (7, 31, 29), 1, -15, 11, torch.float16, True),
            ("hold_grad_zero_len", (5, 17), 1, 8, 0, torch.float32, False),
            ("hold_grad_prime_bf16", (9, 73, 41), 1, 17, 39, torch.bfloat16, False),
        ]

    def _total_narrow_hits() -> int:
        return tracker.counts.get("narrow", 0) + tracker.counts.get("narrow.Tensor", 0)

    with tracker.gems_context():
        for idx, (name, in_shape, dim, start, length, dt, layout, use_tensor_start) in enumerate(view_specs):
            total_cases += 1
            x_npu, x_cpu = _make_base(in_shape, dt, seed=600 + idx)
            if layout == "t":
                x_npu = x_npu.t()
                x_cpu = x_cpu.t()
            elif layout == "sliced":
                x_npu = x_npu[1:, ::2, :]
                x_cpu = x_cpu[1:, ::2, :]

            b = _total_narrow_hits()
            bt = tracker.counts.get("narrow.Tensor", 0)
            if use_tensor_start:
                st_npu = torch.tensor(start, dtype=torch.int64, device="npu")
                st_cpu = torch.tensor(start, dtype=torch.int64)
                y_npu = torch.narrow(x_npu, dim, st_npu, length)
                y_cpu = torch.narrow(x_cpu, dim, st_cpu, length)
                mode_hits["tensor_start"] += tracker.counts.get("narrow.Tensor", 0) - bt
            else:
                y_npu = torch.narrow(x_npu, dim, start, length)
                y_cpu = torch.narrow(x_cpu, dim, start, length)
            mode_hits["eager"] += _total_narrow_hits() - b
            _assert_view_contract(y_npu, x_npu, y_cpu, x_cpu, name)
            cases_passed += 1

        x0_npu, _ = _make_base((12, 8), torch.float32)
        b0 = _total_narrow_hits()
        with torch.no_grad():
            _ = x0_npu.narrow(0, 2, 5)
        mode_hits["no_grad"] += _total_narrow_hits() - b0

        b1 = _total_narrow_hits()
        with torch.inference_mode():
            _ = torch.narrow(x0_npu, 0, 2, 5)
        mode_hits["inference_mode"] += _total_narrow_hits() - b1

        for idx, (name, in_shape, dim, start, length, dt, use_tensor_start) in enumerate(grad_specs):
            total_cases += 1
            x_npu, x_cpu = _make_base(in_shape, dt, seed=700 + idx)
            x_npu = x_npu.detach().requires_grad_(True)
            x_cpu = x_cpu.detach().requires_grad_(True)

            bg = _total_narrow_hits()
            if use_tensor_start:
                y_npu = torch.narrow(x_npu, dim, torch.tensor(start, dtype=torch.int32, device="npu"), length)
                y_cpu = torch.narrow(x_cpu, dim, torch.tensor(start, dtype=torch.int32), length)
            else:
                y_npu = torch.narrow(x_npu, dim, start, length)
                y_cpu = torch.narrow(x_cpu, dim, start, length)
            mode_hits["autograd"] += _total_narrow_hits() - bg
            _assert_view_contract(y_npu, x_npu, y_cpu, x_cpu, f"{name}_fwd")

            g_npu, g_cpu = _make_base(y_cpu.shape, dt, seed=750 + idx)
            y_npu.backward(g_npu)
            y_cpu.backward(g_cpu)
            _assert_close_cpu(x_npu.grad, x_cpu.grad, f"{name}_bwd")
            cases_passed += 1

        total_cases += 1
        bad_npu, _ = _make_base((8, 10), torch.float32)
        raised = False
        try:
            _ = torch.narrow(bad_npu, 1, 7, 5)
        except (RuntimeError, IndexError):
            raised = True
        if not raised:
            raise AssertionError("[error_contract] out-of-bounds narrow(dim=1,start=7,len=5) on size 10 did not raise")
        cases_passed += 1

    return {"cases_passed": cases_passed, "total_cases": total_cases, "mode_hits": mode_hits}


def _test_broadcast_tensors(split: str, tracker: InterceptionTracker) -> Dict[str, Any]:
    cases_passed = 0
    total_cases = 0
    mode_hits = {"eager": 0, "no_grad": 0, "inference_mode": 0, "autograd": 0}

    if split == "dev":
        view_specs = [
            ("pair_2d", [(8, 1), (1, 16)], torch.float32, False),
            ("triple_mixed_rank", [(), (12,), (4, 1, 12)], torch.float16, False),
            ("noncontig_pair", [(16, 1), (9, 1)], torch.bfloat16, True),
        ]
        grad_specs = [
            ("grad_3way_partial", [(1, 16, 1), (4, 1, 32), (32,)], [True, False, True], [0, 2], torch.float32),
            ("grad_pair_fp16", [(8, 1, 16), (1, 12, 1)], [True, True], [0, 1], torch.float16),
        ]
    else:
        view_specs = [
            ("hold_4way_prime", [(7, 1, 1, 41), (13, 1, 41), (29, 1), ()], torch.bfloat16, False),
            ("hold_zero_dim", [(5, 0, 1, 19), (1, 17, 19)], torch.float32, False),
            ("hold_single_noncontig", [(13, 9)], torch.float16, True),
        ]
        grad_specs = [
            ("hold_grad_4way_prime", [(5, 1, 1, 31), (7, 1, 31), (11, 1), ()], [True, True, False, True], [0, 1, 3], torch.bfloat16),
            ("hold_grad_zero", [(3, 0, 1, 11), (1, 7, 11)], [True, True], [0, 1], torch.float32),
        ]

    with tracker.gems_context():
        for idx, (name, shapes, dt, transpose_first) in enumerate(view_specs):
            total_cases += 1
            inps_npu = []
            inps_cpu = []
            for s_i, sh in enumerate(shapes):
                tn, tc = _make_base(sh, dt, seed=800 + idx * 10 + s_i)
                if transpose_first and s_i == 0 and tn.dim() >= 2:
                    tn = tn.t()
                    tc = tc.t()
                inps_npu.append(tn)
                inps_cpu.append(tc)

            b = tracker.counts["broadcast_tensors"]
            outs_npu = torch.broadcast_tensors(*inps_npu)
            mode_hits["eager"] += tracker.counts["broadcast_tensors"] - b
            outs_cpu = torch.broadcast_tensors(*inps_cpu)
            if len(outs_npu) != len(outs_cpu):
                raise AssertionError(f"[{name}] output tuple len mismatch")
            for t_i, (on, oc, in_n, in_c) in enumerate(zip(outs_npu, outs_cpu, inps_npu, inps_cpu)):
                _assert_view_contract(on, in_n, oc, in_c, f"{name}_t{t_i}")
            cases_passed += 1

        t0_n, _ = _make_base((4, 1), torch.float32)
        t1_n, _ = _make_base((1, 6), torch.float32)
        b0 = tracker.counts["broadcast_tensors"]
        with torch.no_grad():
            _ = torch.broadcast_tensors(t0_n, t1_n)
        mode_hits["no_grad"] += tracker.counts["broadcast_tensors"] - b0

        b1 = tracker.counts["broadcast_tensors"]
        with torch.inference_mode():
            _ = torch.broadcast_tensors(t0_n, t1_n)
        mode_hits["inference_mode"] += tracker.counts["broadcast_tensors"] - b1

        for idx, (name, shapes, req_grads, active_outs, dt) in enumerate(grad_specs):
            total_cases += 1
            inps_npu = []
            inps_cpu = []
            for s_i, (sh, rg) in enumerate(zip(shapes, req_grads)):
                tn, tc = _make_base(sh, dt, seed=850 + idx * 10 + s_i)
                inps_npu.append(tn.detach().requires_grad_(rg))
                inps_cpu.append(tc.detach().requires_grad_(rg))

            bg = tracker.counts["broadcast_tensors"]
            outs_npu = torch.broadcast_tensors(*inps_npu)
            mode_hits["autograd"] += tracker.counts["broadcast_tensors"] - bg
            outs_cpu = torch.broadcast_tensors(*inps_cpu)
            for t_i, (on, oc, in_n, in_c) in enumerate(zip(outs_npu, outs_cpu, inps_npu, inps_cpu)):
                _assert_view_contract(on, in_n, oc, in_c, f"{name}_fwd_t{t_i}")

            loss_n = None
            loss_c = None
            for o_i in active_outs:
                wn, wc = _make_base(outs_cpu[o_i].shape, dt, seed=880 + idx * 10 + o_i)
                tn_loss = (outs_npu[o_i] * wn).sum()
                tc_loss = (outs_cpu[o_i] * wc).sum()
                loss_n = tn_loss if loss_n is None else (loss_n + tn_loss)
                loss_c = tc_loss if loss_c is None else (loss_c + tc_loss)
            assert loss_n is not None and loss_c is not None
            loss_n.backward()
            loss_c.backward()
            for s_i, rg in enumerate(req_grads):
                if rg:
                    _assert_close_cpu(inps_npu[s_i].grad, inps_cpu[s_i].grad, f"{name}_bwd_t{s_i}")
            cases_passed += 1

        total_cases += 1
        b_a, _ = _make_base((4, 5), torch.float32)
        b_b, _ = _make_base((4, 3), torch.float32)
        raised = False
        try:
            _ = torch.broadcast_tensors(b_a, b_b)
        except RuntimeError:
            raised = True
        if not raised:
            raise AssertionError("[error_contract] incompatible broadcast_tensors((4,5),(4,3)) did not raise RuntimeError")
        cases_passed += 1

    return {"cases_passed": cases_passed, "total_cases": total_cases, "mode_hits": mode_hits}


def _test_bitwise_and(split: str, tracker: InterceptionTracker) -> Dict[str, Any]:
    cases_passed = 0
    total_cases = 0
    mode_hits = {"eager": 0, "no_grad": 0, "inference_mode": 0, "scalar": 0}

    if split == "dev":
        tensor_specs = [
            ("contig_bool", (257,), (257,), torch.bool, torch.bool, "contig"),
            ("contig_int8", (64, 128), (64, 128), torch.int8, torch.int8, "contig"),
            ("contig_uint8", (64, 128), (64, 128), torch.uint8, torch.uint8, "contig"),
            ("contig_int16", (32, 64), (32, 64), torch.int16, torch.int16, "contig"),
            ("contig_int32", (128, 256), (128, 256), torch.int32, torch.int32, "contig"),
            ("contig_int64", (64, 128), (64, 128), torch.int64, torch.int64, "contig"),
            ("bcast_3d_int32", (8, 1, 64), (1, 12, 64), torch.int32, torch.int32, "contig"),
            ("bcast_3d_bool", (8, 1, 64), (1, 12, 64), torch.bool, torch.bool, "contig"),
            ("noncontig_t_int32", (32, 64), (64, 32), torch.int32, torch.int32, "t_first"),
            ("noncontig_t_uint8", (32, 64), (64, 32), torch.uint8, torch.uint8, "t_first"),
            ("mixed_int8_int32", (16, 32), (1, 32), torch.int8, torch.int32, "contig"),
            ("mixed_bool_int16", (16, 32), (16, 1), torch.bool, torch.int16, "contig"),
        ]
        scalar_specs = [
            ("scalar_int32", (64, 128), torch.int32, 0x55AA, "contig"),
            ("scalar_int64_neg", (33, 65), torch.int64, -7, "contig"),
            ("scalar_bool_true", (129,), torch.bool, True, "contig"),
            ("scalar_bool_false", (129,), torch.bool, False, "contig"),
            ("scalar_uint8", (32, 64), torch.uint8, 0x0F, "contig"),
        ]
    else:
        tensor_specs = [
            ("hold_prime_int32", (97, 4099), (97, 4099), torch.int32, torch.int32, "contig"),
            ("hold_prime_bool", (97, 4099), (97, 4099), torch.bool, torch.bool, "contig"),
            ("hold_prime_uint8", (97, 4099), (97, 4099), torch.uint8, torch.uint8, "contig"),
            ("hold_prime_int64", (97, 4099), (97, 4099), torch.int64, torch.int64, "contig"),
            ("hold_4d_slice_int16", (5, 14, 1, 129), (1, 1, 19, 129), torch.int16, torch.int16, "slice_first"),
            ("hold_4d_slice_bool", (5, 14, 1, 129), (1, 1, 19, 129), torch.bool, torch.bool, "slice_first"),
            ("hold_0d_scalar_tensor", (), (31, 65), torch.int32, torch.int32, "contig"),
            ("hold_empty_0dim", (0, 128), (3, 0, 128), torch.int32, torch.int32, "contig"),
        ]
        scalar_specs = [
            ("hold_scalar_strided_int32", (73, 513), torch.int32, 0x1234567, "step3"),
            ("hold_scalar_strided_uint8", (73, 513), torch.uint8, 0x3C, "step3"),
            ("hold_scalar_strided_bool", (73, 513), torch.bool, True, "step3"),
            ("hold_scalar_strided_int64", (73, 513), torch.int64, -1025, "step3"),
        ]

    with tracker.gems_context():
        for idx, (name, sh_a, sh_b, dt_a, dt_b, layout) in enumerate(tensor_specs):
            total_cases += 1
            a_n, a_c = _make_base(sh_a, dt_a, seed=900 + idx * 2)
            b_n, b_c = _make_base(sh_b, dt_b, seed=901 + idx * 2)
            if layout == "t_first":
                a_n = a_n.t()
                a_c = a_c.t()
            elif layout == "slice_first":
                a_n = a_n[:, ::2, :, :]
                a_c = a_c[:, ::2, :, :]

            b_cnt = tracker.counts.get("__and__.Tensor", 0)
            # Run twice (2-pass launch check for silent no-op without device context guard)
            _ = a_n & b_n
            out_n = a_n & b_n
            mode_hits["eager"] += tracker.counts.get("__and__.Tensor", 0) - b_cnt
            ref_c = a_c & b_c
            _assert_close_cpu(out_n, ref_c, name)
            cases_passed += 1

        for idx, (name, sh_a, dt_a, sc, layout) in enumerate(scalar_specs):
            total_cases += 1
            a_n, a_c = _make_base(sh_a, dt_a, seed=960 + idx)
            if layout == "step3":
                a_n = a_n[:, ::3]
                a_c = a_c[:, ::3]

            bs = tracker.counts.get("__and__.Scalar", 0)
            _ = a_n & sc
            out_n = a_n & sc
            mode_hits["scalar"] += tracker.counts.get("__and__.Scalar", 0) - bs
            ref_c = a_c & sc
            _assert_close_cpu(out_n, ref_c, name)
            cases_passed += 1

        t_a, _ = _make_base((64,), torch.int32)
        t_b, _ = _make_base((64,), torch.int32)
        b0 = tracker.counts.get("__and__.Tensor", 0)
        with torch.no_grad():
            _ = t_a & t_b
        mode_hits["no_grad"] += tracker.counts.get("__and__.Tensor", 0) - b0

        b1 = tracker.counts.get("__and__.Tensor", 0)
        with torch.inference_mode():
            _ = t_a & t_b
        mode_hits["inference_mode"] += tracker.counts.get("__and__.Tensor", 0) - b1

    return {"cases_passed": cases_passed, "total_cases": total_cases, "mode_hits": mode_hits}


# ---------------------------------------------------------------------------
# A0/B0/B1/A1 ABBA Interleaved Cold-Cache Timing vs `torch_npu` CANN 9.0 Native
# ---------------------------------------------------------------------------

def _measure_abba_us(
    native_fn: Callable[[], Any],
    gems_fn: Callable[[], Any],
    *,
    include_func_names: Sequence[str],
    warmup: int = 3,
    iters: int = 8,
) -> Dict[str, float]:
    flush_buf = torch.empty((16 * 1024 * 1024,), dtype=torch.int32, device="npu")

    def _time_block(fn: Callable[[], Any], use_gems_ctx: bool) -> float:
        samples: List[float] = []
        ctx = flag_gems.use_gems(include=list(include_func_names)) if use_gems_ctx else _NullCtx()
        with ctx:
            for _ in range(warmup):
                fn()
            torch.npu.synchronize()
            for _ in range(iters):
                flush_buf.zero_()
                torch.npu.synchronize()
                start_ev = torch.npu.Event(enable_timing=True)
                end_ev = torch.npu.Event(enable_timing=True)
                start_ev.record()
                fn()
                end_ev.record()
                torch.npu.synchronize()
                samples.append(float(start_ev.elapsed_time(end_ev)) * 1000.0)
        return statistics.median(samples)

    a0 = _time_block(native_fn, False)
    b0 = _time_block(gems_fn, True)
    b1 = _time_block(gems_fn, True)
    a1 = _time_block(native_fn, False)
    del flush_buf

    native_us = 0.5 * (a0 + a1)
    gems_us = 0.5 * (b0 + b1)
    speedup = (native_us / gems_us) if gems_us > 0 else 0.0
    return {
        "native_us": round(native_us, 2),
        "gems_us": round(gems_us, 2),
        "speedup": round(speedup, 4),
    }


class _NullCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> None:
        return None


def _benchmark_op(op_id: str, include_func_names: Sequence[str]) -> Dict[str, Any]:
    workloads: Dict[str, Dict[str, float]] = {}

    if op_id == "aten.broadcast_to":
        x_v, _ = _make_base((1, 128, 1, 2048), torch.float16, seed=11)
        workloads["fwd_view_fp16"] = _measure_abba_us(
            lambda: torch.broadcast_to(x_v, (16, 128, 8, 2048)),
            lambda: torch.broadcast_to(x_v, (16, 128, 8, 2048)),
            include_func_names=include_func_names,
        )
        x_g, _ = _make_base((1, 128, 1, 1024), torch.float32, seed=12)
        x_g = x_g.detach().requires_grad_(True)
        g_o, _ = _make_base((8, 128, 4, 1024), torch.float32, seed=13)

        def _bcast_fb() -> Any:
            y = torch.broadcast_to(x_g, (8, 128, 4, 1024))
            return torch.autograd.grad(y, x_g, g_o, retain_graph=False)[0]

        workloads["fwd_bwd_fp32_4M"] = _measure_abba_us(_bcast_fb, _bcast_fb, include_func_names=include_func_names)

    elif op_id == "aten.split_with_sizes":
        x_v, _ = _make_base((16, 256, 2048), torch.float16, seed=21)
        workloads["fwd_view_4seg_fp16"] = _measure_abba_us(
            lambda: torch.split_with_sizes(x_v, [32, 96, 64, 64], 1),
            lambda: torch.split_with_sizes(x_v, [32, 96, 64, 64], 1),
            include_func_names=include_func_names,
        )
        x_g, _ = _make_base((16, 256, 1024), torch.float16, seed=22)
        x_g = x_g.detach().requires_grad_(True)
        gs = [_make_base((16, sz, 1024), torch.float16, seed=23 + i)[0] for i, sz in enumerate([32, 96, 64, 64])]

        def _split_fb() -> Any:
            parts = torch.split_with_sizes(x_g, [32, 96, 64, 64], 1)
            return torch.autograd.grad(parts, x_g, gs, retain_graph=False)[0]

        workloads["fwd_bwd_4seg_fp16_4M"] = _measure_abba_us(_split_fb, _split_fb, include_func_names=include_func_names)

    elif op_id == "aten.narrow":
        x_v, _ = _make_base((16, 256, 2048), torch.float16, seed=31)
        workloads["fwd_view_fp16"] = _measure_abba_us(
            lambda: torch.narrow(x_v, 1, 32, 160),
            lambda: torch.narrow(x_v, 1, 32, 160),
            include_func_names=include_func_names,
        )
        x_g, _ = _make_base((16, 256, 1024), torch.float16, seed=32)
        x_g = x_g.detach().requires_grad_(True)
        g_o, _ = _make_base((16, 160, 1024), torch.float16, seed=33)

        def _narrow_fb() -> Any:
            y = torch.narrow(x_g, 1, 32, 160)
            return torch.autograd.grad(y, x_g, g_o, retain_graph=False)[0]

        workloads["fwd_bwd_fp16_4M"] = _measure_abba_us(_narrow_fb, _narrow_fb, include_func_names=include_func_names)

    elif op_id == "aten.broadcast_tensors":
        a_v, _ = _make_base((16, 1, 2048), torch.float16, seed=41)
        b_v, _ = _make_base((1, 64, 2048), torch.float16, seed=42)
        c_v, _ = _make_base((2048,), torch.float16, seed=43)
        workloads["fwd_view_3way_fp16"] = _measure_abba_us(
            lambda: torch.broadcast_tensors(a_v, b_v, c_v),
            lambda: torch.broadcast_tensors(a_v, b_v, c_v),
            include_func_names=include_func_names,
        )
        a_g = _make_base((8, 1, 1024), torch.float32, seed=44)[0].detach().requires_grad_(True)
        b_g = _make_base((1, 64, 1024), torch.float32, seed=45)[0].detach().requires_grad_(True)
        g0, _ = _make_base((8, 64, 1024), torch.float32, seed=46)
        g1, _ = _make_base((8, 64, 1024), torch.float32, seed=47)

        def _bt_fb() -> Any:
            outs = torch.broadcast_tensors(a_g, b_g)
            return torch.autograd.grad(outs, (a_g, b_g), (g0, g1), retain_graph=False)

        workloads["fwd_bwd_2way_fp32_512K"] = _measure_abba_us(_bt_fb, _bt_fb, include_func_names=include_func_names)

    elif op_id == "aten.__and__":
        a_i32, _ = _make_base((1024, 4096), torch.int32, seed=51)
        b_i32, _ = _make_base((1024, 4096), torch.int32, seed=52)
        workloads["contig_int32_4M"] = _measure_abba_us(lambda: a_i32 & b_i32, lambda: a_i32 & b_i32, include_func_names=include_func_names)

        a_bool, _ = _make_base((1024, 4096), torch.bool, seed=53)
        b_bool, _ = _make_base((1024, 4096), torch.bool, seed=54)
        workloads["contig_bool_4M"] = _measure_abba_us(lambda: a_bool & b_bool, lambda: a_bool & b_bool, include_func_names=include_func_names)

        a_bc, _ = _make_base((64, 1, 1024), torch.int32, seed=55)
        b_bc, _ = _make_base((1, 64, 1024), torch.int32, seed=56)
        workloads["bcast3d_int32_4M"] = _measure_abba_us(lambda: a_bc & b_bc, lambda: a_bc & b_bc, include_func_names=include_func_names)

        workloads["scalar_int32_4M"] = _measure_abba_us(
            lambda: a_i32 & 0x0F0F0F0F,
            lambda: a_i32 & 0x0F0F0F0F,
            include_func_names=include_func_names,
        )

    speedups = [w["speedup"] for w in workloads.values()]
    # For view ops, also explicitly report compute/backward speedup!
    bwd_keys = [k for k in workloads if "bwd" in k or "contig" in k or "bcast" in k]
    compute_speedup = _geomean([workloads[k]["speedup"] for k in bwd_keys]) if bwd_keys else _geomean(speedups)
    return {
        "workloads": workloads,
        "geomean_speedup": round(_geomean(speedups), 4),
        "compute_speedup": round(compute_speedup, 4),
    }


def evaluate(op_id: str, split: str, run_bench: bool, candidate_files: Sequence[str]) -> Dict[str, Any]:
    t0 = time.time()
    if op_id not in REQUIRED_ATEN_KEYS:
        raise ValueError(f"Unsupported op_id: {op_id}")

    req_keys = REQUIRED_ATEN_KEYS[op_id]
    has_triton_jit = False
    fg_root = Path(flag_gems.__file__).resolve().parent.parent
    for rel in candidate_files:
        p = fg_root.parent / rel
        if p.is_file() and p.suffix == ".py":
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if "@triton.jit" in txt or "@pointwise_dynamic" in txt:
                has_triton_jit = True

    tracker = InterceptionTracker(req_keys)
    include_names: List[str] = []
    caught_warnings: List[str] = []
    try:
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            with tracker:
                include_names = list(tracker.include_func_names)
                missing_pre = [k for k, ok in tracker.found_in_full_config.items() if not ok]
                if missing_pre:
                    return {
                        "op_id": op_id,
                        "split": split,
                        "passed": False,
                        "compile_ok": True,
                        "interception": {
                            "ok": False,
                            "found_in_full_config": tracker.found_in_full_config,
                            "call_counts": tracker.counts,
                            "missing_registration": missing_pre,
                        },
                        "has_triton_kernel": has_triton_jit,
                        "error_type": "DispatchRegistrationError",
                        "error": f"Required ATen key(s) {missing_pre} missing from flag_gems._FULL_CONFIG",
                        "elapsed_s": round(time.time() - t0, 2),
                    }
                if op_id == "aten.broadcast_to":
                    suite_res = _test_broadcast_to(split, tracker)
                elif op_id == "aten.split_with_sizes":
                    suite_res = _test_split_with_sizes(split, tracker)
                elif op_id == "aten.narrow":
                    suite_res = _test_narrow(split, tracker)
                elif op_id == "aten.broadcast_tensors":
                    suite_res = _test_broadcast_tensors(split, tracker)
                elif op_id == "aten.__and__":
                    suite_res = _test_bitwise_and(split, tracker)
                else:
                    raise ValueError(op_id)
            for w in wlist:
                msg = str(w.message)
                if "VariableFallbackKernel" in msg or "autograd kernel was not registered" in msg:
                    caught_warnings.append(msg)
    except Exception as exc:
        return {
            "op_id": op_id,
            "split": split,
            "passed": False,
            "compile_ok": not isinstance(exc, (SyntaxError, ImportError)),
            "interception": {
                "found_in_full_config": tracker.found_in_full_config,
                "call_counts": tracker.counts,
            },
            "has_triton_kernel": has_triton_jit,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc()[-2400:],
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Verify required keys were registered AND intercepted!
    missing_reg = [k for k, ok in tracker.found_in_full_config.items() if not ok]
    zero_call_keys = [k for k, c in tracker.counts.items() if c <= 0]
    interception_ok = (len(missing_reg) == 0) and (len(zero_call_keys) == 0)

    if not interception_ok:
        return {
            "op_id": op_id,
            "split": split,
            "passed": False,
            "compile_ok": True,
            "interception": {
                "ok": False,
                "found_in_full_config": tracker.found_in_full_config,
                "call_counts": tracker.counts,
                "missing_registration": missing_reg,
                "unintercepted_keys": zero_call_keys,
            },
            "suite": suite_res,
            "has_triton_kernel": has_triton_jit,
            "autograd_warning_free": len(caught_warnings) == 0,
            "error_type": "DispatchInterceptionError",
            "error": (
                f"Required ATen overloads were not all registered/intercepted via flag_gems.use_gems(): "
                f"missing_in_FULL_CONFIG={missing_reg}, zero_call_overloads={zero_call_keys}"
            ),
            "elapsed_s": round(time.time() - t0, 2),
        }

    perf: Dict[str, Any] = {}
    if run_bench:
        try:
            perf = _benchmark_op(op_id, include_names)
        except Exception as benchexc:
            perf = {"error": f"{type(benchexc).__name__}: {benchexc}"}

    return {
        "op_id": op_id,
        "split": split,
        "passed": True,
        "compile_ok": True,
        "interception": {
            "ok": True,
            "found_in_full_config": tracker.found_in_full_config,
            "call_counts": tracker.counts,
        },
        "suite": suite_res,
        "has_triton_kernel": has_triton_jit,
        "autograd_warning_free": len(caught_warnings) == 0,
        "autograd_warnings": caught_warnings,
        "performance": perf,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--op", required=True, choices=list(REQUIRED_ATEN_KEYS.keys()))
    parser.add_argument("--split", default="dev", choices=["dev", "holdout"])
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--candidate-files", nargs="*", default=[])
    args = parser.parse_args()

    res = evaluate(args.op, args.split, args.bench, args.candidate_files)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    sys.exit(0 if res.get("passed") else 1)


if __name__ == "__main__":
    main()
