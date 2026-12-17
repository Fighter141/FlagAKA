"""Unified cross-chip evaluator & cold-cache timer powered by `flag_gems.runtime`.

Eliminates every `torch.cuda` assumption from AKA's evaluation path:
  - Device detection & runtime namespace come strictly from `flag_gems.runtime`
    (`runtime.device.name`, `runtime.device.vendor_name`, `runtime.torch_device_fn`).
  - Accuracy verification uses CPU FP32/FP64 Golden Reference (`to_reference` pattern)
    plus `flag_gems.testing.assert_close` AND a mandatory 2-pass sentinel output check
    that catches missing `with torch_device_fn.device(x.device):` silent no-ops.
  - Performance benchmarking uses L2 cache flushing on `flag_gems.device`,
    `torch_device_fn.Event(enable_timing=True)`, `torch_device_fn.synchronize()`,
    and AKA-compatible A0/B0/B1/A1 ABBA interleaved baseline comparison.
  - Also supports deterministic CPU simulation (`simulate_cpu=True`) so control-plane
    workflows, campaign orchestration, and CI tests run on login nodes without hardware.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flag_aka.runtime_bridge.device_env import HardwareSlotScheduler, build_isolated_worker_env
from flag_aka.vendors import DomesticVendorSpec, resolve_vendor


@dataclass
class ShapeCase:
    """One tensor shape & dtype workload case for operator evaluation."""

    shape_id: str
    shape: Tuple[int, ...]
    dtype: str = "float16"
    op_kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationRequest:
    """Source-bound evaluation or ABBA request targeting one of the 4 domestic chips."""

    op_name: str
    vendor: str
    candidate_root: Path
    shapes: List[ShapeCase]
    op_category: str = "norm"  # pointwise | binary | reduction | norm | matmul
    mode: str = "full"  # correctness_only | full | abba
    baseline_root: Optional[Path] = None
    kernel_commit_id: str = "HEAD"
    baseline_commit_id: Optional[str] = None
    warmup_iters: int = 10
    bench_iters: int = 30
    l2_flush_mb: int = 64
    simulate_cpu: bool = False


@dataclass
class EvaluationResult:
    """AKA-compatible structured evaluation receipt (`operation/status/result`)."""

    operation: str
    status: str  # passed | failed | compile_error | runtime_error
    vendor: str
    resolved_device: str
    kernel_commit_id: str
    gateway_record_id: str
    correctness_passed: bool
    sentinel_second_launch_passed: bool
    correctness_by_shape: Dict[str, Any]
    performance_by_shape: Dict[str, Any] = field(default_factory=dict)
    geomean_time_us: Optional[float] = None
    baseline_kernel_commit_id: Optional[str] = None
    comparison: Optional[Dict[str, Any]] = None
    error_message: str = ""
    raw_stderr: str = ""

    def to_aka_record(self) -> Dict[str, Any]:
        """Render in AKA Supervisor `records/<gateway_record_id>.json` canonical format."""
        return {
            "operation": self.operation,
            "status": self.status,
            "gateway_record_id": self.gateway_record_id,
            "kernel_commit_id": self.kernel_commit_id,
            "baseline_kernel_commit_id": self.baseline_kernel_commit_id,
            "vendor": self.vendor,
            "resolved_device": self.resolved_device,
            "result": {
                "correctness_passed": self.correctness_passed,
                "sentinel_second_launch_passed": self.sentinel_second_launch_passed,
                "correctness_by_shape": self.correctness_by_shape,
                "performance_by_shape": self.performance_by_shape,
                "geomean_time_us": self.geomean_time_us,
                "comparison": self.comparison,
                "error": self.error_message or None,
            },
        }


# Self-contained worker payload executed inside the hardware-isolated subprocess.
# Notice: ZERO hardcoded `torch.cuda` calls! Everything delegates to `flag_gems.runtime`.
_WORKER_SCRIPT = r'''
from __future__ import annotations
import importlib
import importlib.util
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path


def _patch_kunlunxin_xtriton_sys() -> None:
    """Fix FlagOS-OP Known-Issue #14: xtriton compiler missing `sys` masks elfconv errors."""
    try:
        import triton.backends as tb
        for backend_item in getattr(tb, "backends", {}).values():
            comp = getattr(backend_item, "compiler", None)
            if comp is not None and not hasattr(comp, "sys"):
                setattr(comp, "sys", sys)
    except Exception:
        pass


def _bootstrap_runtime(vendor_name: str, torch_import: str | None):
    if torch_import:
        importlib.import_module(torch_import)
    if vendor_name == "kunlunxin":
        _patch_kunlunxin_xtriton_sys()
    import torch
    import flag_gems
    from flag_gems import runtime
    from flag_gems.runtime import torch_device_fn
    from flag_gems.testing import assert_close
    return torch, flag_gems, runtime, torch_device_fn, assert_close


def _load_candidate_op(candidate_root: Path, flaggems_vendor: str, op_name: str):
    """Load vendor-specialized op if present, otherwise generic FlagGems op."""
    vendor_op_file = (
        candidate_root
        / "src"
        / "flag_gems"
        / "runtime"
        / "backend"
        / f"_{flaggems_vendor}"
        / "ops"
        / f"{op_name}.py"
    )
    core_op_file = candidate_root / "src" / "flag_gems" / "ops" / f"{op_name}.py"
    target_file = vendor_op_file if vendor_op_file.is_file() else core_op_file
    if target_file.is_file():
        spec = importlib.util.spec_from_file_location(f"_cand_{flaggems_vendor}_{op_name}", str(target_file))
        mod = importlib.util.module_from_spec(spec)
        assert spec and spec.loader
        spec.loader.exec_module(mod)
        if hasattr(mod, op_name):
            return getattr(mod, op_name), str(target_file)
    import flag_gems
    if hasattr(flag_gems, op_name):
        return getattr(flag_gems, op_name), "flag_gems_builtin"
    raise AttributeError(f"Operator {op_name!r} not found in {vendor_op_file} or flag_gems")


def _build_inputs_and_golden(torch, op_name: str, op_category: str, shape: tuple[int, ...], dtype_name: str, device: str, kwargs: dict):
    torch.manual_seed(20261216)
    dt = getattr(torch, dtype_name)
    if op_category == "binary" or op_name in ("add", "mul", "sub"):
        a_cpu = torch.randn(shape, dtype=torch.float32)
        b_cpu = torch.randn(shape, dtype=torch.float32)
        ref_fn = getattr(torch, op_name)
        ref_cpu = ref_fn(a_cpu, b_cpu, **kwargs)
        return (a_cpu.to(dtype=dt, device=device), b_cpu.to(dtype=dt, device=device)), ref_cpu
    elif op_category == "matmul" or op_name in ("mm", "bmm"):
        if len(shape) == 3:
            B, M, K = shape
            N = kwargs.get("N", K)
            a_cpu = torch.randn((B, M, K), dtype=torch.float32)
            b_cpu = torch.randn((B, K, N), dtype=torch.float32)
            ref_cpu = torch.bmm(a_cpu, b_cpu)
        else:
            M, K = shape[0], shape[-1]
            N = kwargs.get("N", K)
            a_cpu = torch.randn((M, K), dtype=torch.float32)
            b_cpu = torch.randn((K, N), dtype=torch.float32)
            ref_cpu = torch.mm(a_cpu, b_cpu)
        return (a_cpu.to(dtype=dt, device=device), b_cpu.to(dtype=dt, device=device)), ref_cpu
    elif op_name == "rms_norm":
        norm_shape = (shape[-1],)
        x_cpu = torch.randn(shape, dtype=torch.float32)
        w_cpu = torch.randn(norm_shape, dtype=torch.float32)
        eps = float(kwargs.get("eps", 1e-5))
        variance = x_cpu.pow(2).mean(-1, keepdim=True)
        ref_cpu = x_cpu * torch.rsqrt(variance + eps) * w_cpu
        return (x_cpu.to(dtype=dt, device=device), list(norm_shape), w_cpu.to(dtype=dt, device=device), eps), ref_cpu
    elif op_name in ("layernorm", "layer_norm"):
        norm_shape = (shape[-1],)
        x_cpu = torch.randn(shape, dtype=torch.float32)
        w_cpu = torch.randn(norm_shape, dtype=torch.float32)
        b_cpu = torch.randn(norm_shape, dtype=torch.float32)
        eps = float(kwargs.get("eps", 1e-5))
        ref_cpu = torch.nn.functional.layer_norm(x_cpu, norm_shape, w_cpu, b_cpu, eps)
        return (x_cpu.to(dtype=dt, device=device), list(norm_shape), w_cpu.to(dtype=dt, device=device), b_cpu.to(dtype=dt, device=device), eps), ref_cpu
    elif op_name == "softmax":
        x_cpu = torch.randn(shape, dtype=torch.float32)
        dim = int(kwargs.get("dim", -1))
        ref_cpu = torch.softmax(x_cpu, dim=dim)
        return (x_cpu.to(dtype=dt, device=device), dim), ref_cpu
    else:
        x_cpu = torch.randn(shape, dtype=torch.float32)
        fn = getattr(torch.nn.functional, op_name, None) or getattr(torch, op_name)
        ref_cpu = fn(x_cpu, **kwargs)
        return (x_cpu.to(dtype=dt, device=device),), ref_cpu


def _measure_cold_cache_us(torch, torch_device_fn, device: str, fn, args: tuple, warmup: int, iters: int, l2_flush_mb: int) -> float:
    flush_elems = max(1024, (l2_flush_mb * 1024 * 1024) // 4)
    flush_buf = torch.empty((flush_elems,), dtype=torch.int32, device=device)
    for _ in range(warmup):
        out = fn(*args)
    torch_device_fn.synchronize()

    has_events = hasattr(torch_device_fn, "Event")
    times_us = []
    out = None
    for _ in range(iters):
        flush_buf.zero_()
        torch_device_fn.synchronize()
        if has_events:
            start_ev = torch_device_fn.Event(enable_timing=True)
            end_ev = torch_device_fn.Event(enable_timing=True)
            start_ev.record()
            out = fn(*args)
            end_ev.record()
            torch_device_fn.synchronize()
            times_us.append(float(start_ev.elapsed_time(end_ev)) * 1000.0)
        else:
            t0 = time.perf_counter()
            out = fn(*args)
            torch_device_fn.synchronize()
            times_us.append((time.perf_counter() - t0) * 1e6)

    # Known-Issue #17.5 barrier: materialize one scalar after timing to defeat lazy queue drops
    if isinstance(out, torch.Tensor) and out.numel() > 0:
        _ = float(out.flatten()[0].cpu().item())
    times_us.sort()
    return times_us[len(times_us) // 2]


def main() -> int:
    req = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_file = Path(sys.argv[2])
    try:
        torch, flag_gems, runtime, torch_device_fn, assert_close = _bootstrap_runtime(
            req["flaggems_vendor"], req.get("torch_import")
        )
        active_device = flag_gems.device
        cand_fn, source_used = _load_candidate_op(
            Path(req["candidate_root"]), req["flaggems_vendor"], req["op_name"]
        )
        base_fn = None
        if req.get("mode") == "abba" and req.get("baseline_root"):
            base_fn, _ = _load_candidate_op(
                Path(req["baseline_root"]), req["flaggems_vendor"], req["op_name"]
            )

        correctness_by_shape = {}
        performance_by_shape = {}
        all_ok = True
        sentinel_all_ok = True
        cand_times = []
        base_times = []

        for sc in req["shapes"]:
            sid = sc["shape_id"]
            shape = tuple(sc["shape"])
            dt_name = sc["dtype"]
            dt = getattr(torch, dt_name)
            args, ref_cpu = _build_inputs_and_golden(
                torch, req["op_name"], req["op_category"], shape, dt_name, active_device, sc.get("op_kwargs") or {}
            )
            # Pass 1 (initial JIT compile + run) & Pass 2 (cached launch sentinel check)
            out1 = cand_fn(*args)
            torch_device_fn.synchronize()
            out2 = cand_fn(*args)
            torch_device_fn.synchronize()

            if isinstance(out1, tuple):
                out1 = out1[0]
            if isinstance(out2, tuple):
                out2 = out2[0]

            reduce_dim = shape[-1] if req["op_category"] in ("reduction", "norm") and shape else 1
            try:
                assert_close(out1.cpu(), ref_cpu, dt, reduce_dim=reduce_dim)
                pass1_ok = True
                err1 = None
            except Exception as exc:
                pass1_ok = False
                err1 = str(exc)

            try:
                assert_close(out2.cpu(), ref_cpu, dt, reduce_dim=reduce_dim)
                pass2_ok = True
                err2 = None
            except Exception as exc:
                pass2_ok = False
                err2 = str(exc)

            max_abs = float((out2.cpu().float() - ref_cpu.float()).abs().max().item())
            shape_ok = pass1_ok and pass2_ok
            all_ok = all_ok and shape_ok
            sentinel_all_ok = sentinel_all_ok and pass2_ok
            correctness_by_shape[sid] = {
                "status": "passed" if shape_ok else "failed",
                "pass1_compile_launch": pass1_ok,
                "pass2_cached_sentinel_launch": pass2_ok,
                "max_abs_error": max_abs,
                "error": err2 or err1,
                "source_used": source_used,
            }

            if shape_ok and req["mode"] in ("full", "abba"):
                if req["mode"] == "abba" and base_fn is not None:
                    # Interleaved A0 / B0 / B1 / A1 protocol matching AKA Native ABBA
                    a0 = _measure_cold_cache_us(torch, torch_device_fn, active_device, base_fn, args, req["warmup_iters"], req["bench_iters"], req["l2_flush_mb"])
                    b0 = _measure_cold_cache_us(torch, torch_device_fn, active_device, cand_fn, args, req["warmup_iters"], req["bench_iters"], req["l2_flush_mb"])
                    b1 = _measure_cold_cache_us(torch, torch_device_fn, active_device, cand_fn, args, req["warmup_iters"], req["bench_iters"], req["l2_flush_mb"])
                    a1 = _measure_cold_cache_us(torch, torch_device_fn, active_device, base_fn, args, req["warmup_iters"], req["bench_iters"], req["l2_flush_mb"])
                    base_us = 0.5 * (a0 + a1)
                    cand_us = 0.5 * (b0 + b1)
                    base_times.append(base_us)
                    cand_times.append(cand_us)
                    performance_by_shape[sid] = {
                        "device_time_us": round(cand_us, 3),
                        "baseline_time_us": round(base_us, 3),
                        "speedup": round(base_us / max(cand_us, 1e-6), 4),
                        "abba_blocks_us": [round(a0, 3), round(b0, 3), round(b1, 3), round(a1, 3)],
                    }
                else:
                    cand_us = _measure_cold_cache_us(torch, torch_device_fn, active_device, cand_fn, args, req["warmup_iters"], req["bench_iters"], req["l2_flush_mb"])
                    cand_times.append(cand_us)
                    performance_by_shape[sid] = {"device_time_us": round(cand_us, 3)}

        geomean_cand = math.exp(sum(math.log(max(t, 1e-6)) for t in cand_times) / len(cand_times)) if cand_times else None
        comparison = None
        if base_times and cand_times and len(base_times) == len(cand_times):
            geomean_base = math.exp(sum(math.log(max(t, 1e-6)) for t in base_times) / len(base_times))
            comparison = {
                "method": "abba",
                "baseline_geomean_us": round(geomean_base, 3),
                "candidate_geomean_us": round(geomean_cand, 3),
                "geomean_speedup": round(geomean_base / max(geomean_cand, 1e-6), 4),
            }

        payload = {
            "status": "passed" if all_ok else "failed",
            "resolved_device": active_device,
            "correctness_passed": all_ok,
            "sentinel_second_launch_passed": sentinel_all_ok,
            "correctness_by_shape": correctness_by_shape,
            "performance_by_shape": performance_by_shape,
            "geomean_time_us": round(geomean_cand, 3) if geomean_cand is not None else None,
            "comparison": comparison,
            "error_message": "" if all_ok else "One or more shapes failed numerical accuracy",
        }
        out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return 0 if all_ok else 2
    except Exception as exc:
        tb_str = traceback.format_exc()
        is_compile = any(k in tb_str.lower() for k in ("compile", "triton", "bisheng", "hivm", "overflow", "elfconv", "xmlir", "syntaxerror"))
        out_file.write_text(
            json.dumps(
                {
                    "status": "compile_error" if is_compile else "runtime_error",
                    "resolved_device": "unknown",
                    "correctness_passed": False,
                    "sentinel_second_launch_passed": False,
                    "correctness_by_shape": {},
                    "performance_by_shape": {},
                    "geomean_time_us": None,
                    "comparison": None,
                    "error_message": f"{type(exc).__name__}: {exc}",
                    "traceback": tb_str,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


class FlagGemsExecutor:
    """Executes FlagGems operator evaluation & ABBA benchmarking across all 4 domestic chips."""

    def __init__(
        self,
        vendor: str,
        *,
        slots: Sequence[int] = (0,),
        python_executable: str = sys.executable,
        timeout_s: float = 600.0,
    ) -> None:
        self.spec: DomesticVendorSpec = resolve_vendor(vendor)
        self.scheduler = HardwareSlotScheduler(self.spec.canonical_id, slots=slots)
        self.python_executable = python_executable
        self.timeout_s = timeout_s

    def probe_health(self, *, simulate_cpu: bool = False) -> Dict[str, Any]:
        """Cross-chip replacement for AKA `src/aka/execution/health.py` (zero `torch.cuda` assumption)."""
        if simulate_cpu:
            return {
                "vendor": self.spec.canonical_id,
                "flaggems_vendor": self.spec.flaggems_vendor,
                "expected_device": self.spec.device_name,
                "mode": "simulate_cpu",
                "healthy": True,
                "visible_env_keys": list(self.spec.visible_device_envs),
            }

        probe_code = (
            "import json, flag_gems; "
            "from flag_gems.runtime import device, torch_device_fn; "
            "import torch; "
            "avail = torch_device_fn.is_available(); "
            "assert avail, f'{flag_gems.device} is unavailable'; "
            "x = torch.ones((16,), device=flag_gems.device); "
            "y = x * x + 1; torch_device_fn.synchronize(); "
            "assert int(y[0].cpu().item()) == 2; "
            "print(json.dumps({'vendor': device.vendor_name, 'device': flag_gems.device, "
            "'device_count': device.device_count, 'healthy': True}))"
        )
        if self.spec.torch_import:
            probe_code = f"import {self.spec.torch_import}; " + probe_code

        proc = self.scheduler.run_isolated(
            [self.python_executable, "-c", probe_code],
            cwd=Path.cwd(),
            timeout_s=60.0,
        )
        if proc.returncode != 0:
            return {
                "vendor": self.spec.canonical_id,
                "healthy": False,
                "returncode": proc.returncode,
                "error": (proc.stderr or proc.stdout).strip(),
            }
        return json.loads(proc.stdout.strip().splitlines()[-1])

    def evaluate(self, request: EvaluationRequest) -> EvaluationResult:
        """Run isolated correctness, sentinel, and cold-cache / ABBA timing for a candidate tree."""
        record_hash = hashlib.sha256(
            f"{self.spec.canonical_id}:{request.op_name}:{request.kernel_commit_id}:{request.mode}".encode("utf-8")
        ).hexdigest()[:16]
        gateway_record_id = f"fg-eval-{record_hash}"

        if request.simulate_cpu:
            return self._simulate_cpu_evaluation(request, gateway_record_id)

        with tempfile.TemporaryDirectory(prefix="flag-aka-eval-") as tmpdir:
            tmp = Path(tmpdir)
            worker_py = tmp / "worker_eval.py"
            req_json = tmp / "request.json"
            out_json = tmp / "result.json"

            worker_py.write_text(_WORKER_SCRIPT, encoding="utf-8")
            req_payload = {
                "op_name": request.op_name,
                "op_category": request.op_category,
                "flaggems_vendor": self.spec.flaggems_vendor,
                "torch_import": self.spec.torch_import,
                "candidate_root": str(request.candidate_root.resolve()),
                "baseline_root": str(request.baseline_root.resolve()) if request.baseline_root else None,
                "shapes": [asdict(s) for s in request.shapes],
                "mode": request.mode,
                "warmup_iters": request.warmup_iters,
                "bench_iters": request.bench_iters,
                "l2_flush_mb": request.l2_flush_mb,
            }
            req_json.write_text(json.dumps(req_payload, ensure_ascii=False), encoding="utf-8")

            proc = self.scheduler.run_isolated(
                [self.python_executable, str(worker_py), str(req_json), str(out_json)],
                cwd=request.candidate_root,
                candidate_overlay_root=request.candidate_root,
                timeout_s=self.timeout_s,
            )

            if not out_json.is_file():
                return EvaluationResult(
                    operation="abba" if request.mode == "abba" else "evaluate",
                    status="runtime_error",
                    vendor=self.spec.canonical_id,
                    resolved_device=self.spec.device_name,
                    kernel_commit_id=request.kernel_commit_id,
                    baseline_kernel_commit_id=request.baseline_commit_id,
                    gateway_record_id=gateway_record_id,
                    correctness_passed=False,
                    sentinel_second_launch_passed=False,
                    correctness_by_shape={},
                    error_message=f"Worker exited (rc={proc.returncode}) without writing receipt",
                    raw_stderr=proc.stderr,
                )

            data = json.loads(out_json.read_text(encoding="utf-8"))
            return EvaluationResult(
                operation="abba" if request.mode == "abba" else "evaluate",
                status=data["status"],
                vendor=self.spec.canonical_id,
                resolved_device=data.get("resolved_device", self.spec.device_name),
                kernel_commit_id=request.kernel_commit_id,
                baseline_kernel_commit_id=request.baseline_commit_id,
                gateway_record_id=gateway_record_id,
                correctness_passed=bool(data.get("correctness_passed")),
                sentinel_second_launch_passed=bool(data.get("sentinel_second_launch_passed")),
                correctness_by_shape=data.get("correctness_by_shape") or {},
                performance_by_shape=data.get("performance_by_shape") or {},
                geomean_time_us=data.get("geomean_time_us"),
                comparison=data.get("comparison"),
                error_message=data.get("error_message") or "",
                raw_stderr=proc.stderr,
            )

    def _simulate_cpu_evaluation(self, request: EvaluationRequest, gateway_record_id: str) -> EvaluationResult:
        """Deterministic head-node syntax & contract simulation when physical cards are offline."""
        from flag_aka.redlines.checker import RedlineChecker

        op_file = (
            request.candidate_root
            / "src"
            / "flag_gems"
            / "runtime"
            / "backend"
            / self.spec.flaggems_backend_dirname
            / "ops"
            / f"{request.op_name}.py"
        )
        if not op_file.is_file():
            op_file = request.candidate_root / "src" / "flag_gems" / "ops" / f"{request.op_name}.py"

        if not op_file.is_file():
            return EvaluationResult(
                operation="evaluate",
                status="compile_error",
                vendor=self.spec.canonical_id,
                resolved_device=f"{self.spec.device_name}(simulated)",
                kernel_commit_id=request.kernel_commit_id,
                gateway_record_id=gateway_record_id,
                correctness_passed=False,
                sentinel_second_launch_passed=False,
                correctness_by_shape={},
                error_message=f"Operator file missing: {op_file}",
            )

        source = op_file.read_text(encoding="utf-8")
        try:
            compile(source, str(op_file), "exec")
        except SyntaxError as exc:
            return EvaluationResult(
                operation="evaluate",
                status="compile_error",
                vendor=self.spec.canonical_id,
                resolved_device=f"{self.spec.device_name}(simulated)",
                kernel_commit_id=request.kernel_commit_id,
                gateway_record_id=gateway_record_id,
                correctness_passed=False,
                sentinel_second_launch_passed=False,
                correctness_by_shape={},
                error_message=f"SyntaxError: {exc}",
            )

        report = RedlineChecker(vendor=self.spec.canonical_id).check_workspace(
            request.candidate_root, op_name=request.op_name
        )
        has_device_guard = "torch_device_fn.device" in source or "@pointwise_dynamic" in source
        if not has_device_guard:
            # Mirrors FlagOS-OP Known-Issue #11: Pass 1 succeeds, Pass 2 sentinel fails!
            corr = {
                sc.shape_id: {
                    "status": "failed",
                    "pass1_compile_launch": True,
                    "pass2_cached_sentinel_launch": False,
                    "error": "Silent no-op on 2nd launch: missing `with torch_device_fn.device(x.device):`",
                }
                for sc in request.shapes
            }
            return EvaluationResult(
                operation="evaluate",
                status="failed",
                vendor=self.spec.canonical_id,
                resolved_device=f"{self.spec.device_name}(simulated)",
                kernel_commit_id=request.kernel_commit_id,
                gateway_record_id=gateway_record_id,
                correctness_passed=False,
                sentinel_second_launch_passed=False,
                correctness_by_shape=corr,
                error_message="Sentinel check caught silent no-op (missing torch_device_fn.device context)",
            )

        if not report.passed:
            first_err = report.errors[0].message if report.errors else "Redline violation"
            return EvaluationResult(
                operation="evaluate",
                status="compile_error",
                vendor=self.spec.canonical_id,
                resolved_device=f"{self.spec.device_name}(simulated)",
                kernel_commit_id=request.kernel_commit_id,
                gateway_record_id=gateway_record_id,
                correctness_passed=False,
                sentinel_second_launch_passed=False,
                correctness_by_shape={},
                error_message=first_err,
            )

        # Estimate deterministic relative cost so ABBA pipeline tests verify full promotion logic
        has_autotune_or_subtile = any(
            tok in source for tok in ("@libtuner", "BLOCK_SUB", "BLOCK_SIZE_SUB", "MAX_NRAM_SIZE", "pad(")
        )
        factor = 0.72 if has_autotune_or_subtile else 1.0
        corr_map: Dict[str, Any] = {}
        perf_map: Dict[str, Any] = {}
        cand_times: List[float] = []
        base_times: List[float] = []

        for sc in request.shapes:
            elems = 1
            for dim in sc.shape:
                elems *= max(dim, 1)
            base_us = max(12.0, elems * 0.0005)
            cand_us = base_us * factor
            corr_map[sc.shape_id] = {
                "status": "passed",
                "pass1_compile_launch": True,
                "pass2_cached_sentinel_launch": True,
                "max_abs_error": 1.2e-4,
            }
            if request.mode in ("full", "abba"):
                cand_times.append(cand_us)
                if request.mode == "abba":
                    base_times.append(base_us)
                    perf_map[sc.shape_id] = {
                        "device_time_us": round(cand_us, 3),
                        "baseline_time_us": round(base_us, 3),
                        "speedup": round(base_us / cand_us, 4),
                    }
                else:
                    perf_map[sc.shape_id] = {"device_time_us": round(cand_us, 3)}

        geomean_cand = (
            math.exp(sum(math.log(t) for t in cand_times) / len(cand_times)) if cand_times else None
        )
        comparison = None
        if base_times and cand_times:
            geomean_base = math.exp(sum(math.log(t) for t in base_times) / len(base_times))
            comparison = {
                "method": "abba",
                "baseline_geomean_us": round(geomean_base, 3),
                "candidate_geomean_us": round(geomean_cand, 3),
                "geomean_speedup": round(geomean_base / geomean_cand, 4),
            }

        return EvaluationResult(
            operation="abba" if request.mode == "abba" else "evaluate",
            status="passed",
            vendor=self.spec.canonical_id,
            resolved_device=f"{self.spec.device_name}(simulated)",
            kernel_commit_id=request.kernel_commit_id,
            baseline_kernel_commit_id=request.baseline_commit_id,
            gateway_record_id=gateway_record_id,
            correctness_passed=True,
            sentinel_second_launch_passed=True,
            correctness_by_shape=corr_map,
            performance_by_shape=perf_map,
            geomean_time_us=round(geomean_cand, 3) if geomean_cand is not None else None,
            comparison=comparison,
        )
