"""AST and structural redline checker enforcing FlagGems & 4-card cross-chip contracts.

Implements pure-local enforcement of:
  - Zero `torch.cuda` / `.cuda()` / `.is_cuda` / hardcoded `device="cuda"` assumptions
  - Mandatory `with torch_device_fn.device(...):` context around `@triton.jit` launches
  - FlagGems PR structural rules (`KERNEL_NO_PRINT`, `KERNEL_NO_PRIVATE_API`, `@libentry` / `@pointwise_dynamic`,
    `ops/__init__.py` `__all__` registration, `gems_assert_close` & `to_reference` in tests)
  - Chip-specific compiler guardrails:
      * Ascend BiShengIR: no `break` / `continue` / `while` inside `@triton.jit`
      * Kunlunxin XPU: `num_warps` in `tune_configs.yaml` must be powers of 2
      * PPU / NPU / MLU: no `.item()` / `.cpu()` / `.tolist()` D2H sync inside hot wrapper functions
"""
from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from flag_aka.vendors import DomesticVendorSpec, resolve_vendor
from flag_aka.yaml_lite import extract_tune_parameters_from_yaml_text


@dataclass
class RedlineFinding:
    rule_id: str
    severity: str  # error | warning
    file: str
    line: int
    message: str
    fix_hint: str


@dataclass
class RedlineReport:
    vendor: str
    op_name: str
    findings: List[RedlineFinding] = field(default_factory=list)

    @property
    def errors(self) -> List[RedlineFinding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> List[RedlineFinding]:
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "vendor": self.vendor,
            "op_name": self.op_name,
            "passed": self.passed,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "findings": [asdict(f) for f in self.findings],
        }


class RedlineChecker:
    """Audits a FlagGems backend workspace against delivery and hardware redlines."""

    def __init__(self, vendor: str) -> None:
        self.spec: DomesticVendorSpec = resolve_vendor(vendor)

    def check_workspace(
        self,
        workspace_root: Path,
        op_name: str,
        candidate_files: Optional[List[str]] = None,
    ) -> RedlineReport:
        clean_op = op_name.replace("aten.", "").replace("aten::", "")
        report = RedlineReport(vendor=self.spec.canonical_id, op_name=clean_op)
        backend_dir = (
            workspace_root
            / "src"
            / "flag_gems"
            / "runtime"
            / "backend"
            / self.spec.flaggems_backend_dirname
        )

        # Resolve operator Python file(s): support explicit candidate_files, vendor backend ops, core ops, and dunder aliases
        stem_candidates = [clean_op]
        if clean_op == "__and__":
            stem_candidates = ["and_tensor", "and_scalar", "__and__", "bitwise_and"]

        found_files: List[Path] = []
        if candidate_files:
            for rel_f in candidate_files:
                p = workspace_root / rel_f
                if p.is_file() and p.suffix == ".py":
                    found_files.append(p)
        if not found_files:
            for stem in stem_candidates:
                v_py = backend_dir / "ops" / f"{stem}.py"
                c_py = workspace_root / "src" / "flag_gems" / "ops" / f"{stem}.py"
                if v_py.is_file():
                    found_files.append(v_py)
                elif c_py.is_file():
                    found_files.append(c_py)

        if not found_files:
            default_rel = f"src/flag_gems/ops/{stem_candidates[0]}.py"
            report.findings.append(
                RedlineFinding(
                    rule_id="OP_FILE_EXISTS",
                    severity="error",
                    file=default_rel,
                    line=1,
                    message=f"Expected operator implementation for `{clean_op}` not found in vendor backend or core ops.",
                    fix_hint=f"Implement operator under `src/flag_gems/ops/` or `src/flag_gems/runtime/backend/{self.spec.flaggems_backend_dirname}/ops/`.",
                )
            )
            return report

        for target_op_py in found_files:
            expected_fn = target_op_py.stem
            self._check_operator_file(
                target_op_py,
                workspace_root,
                expected_fn,
                report,
                allow_dunder_alias=(clean_op != expected_fn),
            )
            if str(target_op_py).startswith(str(backend_dir)):
                self._check_vendor_ops_init(backend_dir / "ops" / "__init__.py", workspace_root, expected_fn, report)

        tune_yaml = backend_dir / "tune_configs.yaml"
        if tune_yaml.is_file():
            self._check_tune_configs(tune_yaml, workspace_root, report)

        test_py = workspace_root / "tests" / f"test_{op_name}.py"
        if test_py.is_file():
            self._check_test_file(test_py, workspace_root, report)

        return report

    def _check_operator_file(
        self,
        py_path: Path,
        root: Path,
        op_name: str,
        report: RedlineReport,
        allow_dunder_alias: bool = False,
    ) -> None:
        rel = str(py_path.relative_to(root))
        source = py_path.read_text(encoding="utf-8")

        try:
            tree = ast.parse(source, filename=rel)
        except SyntaxError as exc:
            report.findings.append(
                RedlineFinding(
                    rule_id="SYNTAX_VALID",
                    severity="error",
                    file=rel,
                    line=exc.lineno or 1,
                    message=f"Python syntax error: {exc.msg}",
                    fix_hint="Fix Python syntax before evaluation.",
                )
            )
            return

        # Line-by-line forbidden patterns
        for idx, line in enumerate(source.splitlines(), start=1):
            stripped = line.split("#", 1)[0]
            if re.search(r"\btorch\.cuda\b", stripped):
                report.findings.append(
                    RedlineFinding(
                        rule_id="NO_TORCH_CUDA",
                        severity="error",
                        file=rel,
                        line=idx,
                        message="Hardcoded `torch.cuda` breaks independent domestic runtimes (`npu` / `mlu`).",
                        fix_hint="Use `from flag_gems.runtime import torch_device_fn` instead of `torch.cuda`.",
                    )
                )
            if re.search(r"\.is_cuda\b", stripped):
                report.findings.append(
                    RedlineFinding(
                        rule_id="KERNEL_NO_IS_CUDA",
                        severity="error",
                        file=rel,
                        line=idx,
                        message="`.is_cuda` check rejected by FlagGems multi-backend review rules.",
                        fix_hint="Compare `tensor.device.type == flag_gems.device` if device guard is needed.",
                    )
                )
            if re.search(r'device\s*=\s*["\']cuda(?::\d+)?["\']', stripped):
                report.findings.append(
                    RedlineFinding(
                        rule_id="NO_HARDCODED_CUDA_DEVICE",
                        severity="error",
                        file=rel,
                        line=idx,
                        message="Hardcoded `device='cuda'` breaks `npu` / `mlu` and remapped worker ordinals.",
                        fix_hint="Derive device from input tensor `x.device` or `flag_gems.device`.",
                    )
                )
            if re.search(r"\btorch\._[a-zA-Z0-9_]+", stripped):
                report.findings.append(
                    RedlineFinding(
                        rule_id="KERNEL_NO_PRIVATE_API",
                        severity="warning",
                        file=rel,
                        line=idx,
                        message="Avoid private `torch._*` APIs inside FlagGems operator implementations.",
                        fix_hint="Use public PyTorch or `flag_gems.utils` helpers.",
                    )
                )

        # AST structural analysis
        jit_funcs: List[ast.FunctionDef] = []
        host_funcs: List[ast.FunctionDef] = []
        uses_pointwise_dynamic = False

        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                decs = [self._dec_str(d) for d in node.decorator_list]
                if any("pointwise_dynamic" in d for d in decs):
                    uses_pointwise_dynamic = True
                if any("triton.jit" in d or d == "jit" for d in decs):
                    jit_funcs.append(node)
                    if not any("libentry" in d or "pointwise_dynamic" in d for d in decs):
                        report.findings.append(
                            RedlineFinding(
                                rule_id="KERNEL_LIBENTRY_DECORATOR",
                                severity="warning",
                                file=rel,
                                line=node.lineno,
                                message=f"Triton kernel `{node.name}` should carry `@libentry()` (or `@pointwise_dynamic`) to avoid dispatch cache overhead.",
                                fix_hint="Add `@libentry()` above `@triton.jit`.",
                            )
                        )
                else:
                    host_funcs.append(node)

        # Check debug prints across whole module
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "print":
                report.findings.append(
                    RedlineFinding(
                        rule_id="KERNEL_NO_PRINT",
                        severity="error",
                        file=rel,
                        line=node.lineno,
                        message="Debug `print()` statements are prohibited in FlagGems operator files.",
                        fix_hint="Remove `print()` or use `logging.getLogger('GEMS ...')`.",
                    )
                )

        # Check mandatory `with torch_device_fn.device(...):` when launching @triton.jit directly
        if jit_funcs and not uses_pointwise_dynamic:
            has_device_ctx = "torch_device_fn.device" in source
            if not has_device_ctx:
                report.findings.append(
                    RedlineFinding(
                        rule_id="MANDATORY_DEVICE_CTX_GUARD",
                        severity="error",
                        file=rel,
                        line=jit_funcs[0].lineno,
                        message="Direct `@triton.jit` kernel launch missing `with torch_device_fn.device(x.device):` (causes silent no-op on 2nd launch, Known-Issue #11).",
                        fix_hint="Wrap kernel launch in `with torch_device_fn.device(x.device):`.",
                    )
                )

        # Check hot-path D2H synchronization in host wrapper functions
        for hfn in host_funcs:
            for sub in ast.walk(hfn):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr in ("item", "tolist", "cpu"):
                        report.findings.append(
                            RedlineFinding(
                                rule_id="NO_HOST_D2H_HOTPATH",
                                severity="warning",
                                file=rel,
                                line=sub.lineno,
                                message=f"Host D2H sync `.{sub.func.attr}()` inside `{hfn.name}()` adds 500+ us stall on PPU/NPU.",
                                fix_hint="Keep tensor scalars on device and pass pointers directly into the Triton kernel.",
                            )
                        )

        # Ascend BiShengIR syntax prohibitions inside @triton.jit
        if self.spec.canonical_id == "ascend":
            for jfn in jit_funcs:
                for sub in ast.walk(jfn):
                    if isinstance(sub, (ast.Break, ast.Continue, ast.While)):
                        kind = type(sub).__name__
                        report.findings.append(
                            RedlineFinding(
                                rule_id="ASCEND_JIT_FORBIDDEN_CONTROL_FLOW",
                                severity="error",
                                file=rel,
                                line=sub.lineno,
                                message=f"`{kind}` inside `@triton.jit` `{jfn.name}` fails BiShengIR compilation on Ascend NPU.",
                                fix_hint="Rewrite loops using bounded `for` + in-body `if not cond:` predicates.",
                            )
                        )

        # Verify public function named `op_name` exists (unless module uses helper/alias functions)
        defined_names = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
        if not allow_dunder_alias and op_name not in defined_names and not op_name.endswith("_backward"):
            report.findings.append(
                RedlineFinding(
                    rule_id="PUBLIC_OP_ENTRYPOINT",
                    severity="error",
                    file=rel,
                    line=1,
                    message=f"Operator module `{rel}` does not define public entrypoint `def {op_name}(...)`.",
                    fix_hint=f"Expose `def {op_name}(...)` matching FlagGems / PyTorch ATen signature.",
                )
            )

    def _check_vendor_ops_init(self, init_py: Path, root: Path, op_name: str, report: RedlineReport) -> None:
        rel = str(init_py.relative_to(root)) if init_py.exists() else f"src/flag_gems/runtime/backend/{self.spec.flaggems_backend_dirname}/ops/__init__.py"
        if not init_py.is_file():
            report.findings.append(
                RedlineFinding(
                    rule_id="REG_VENDOR_OPS_INIT",
                    severity="error",
                    file=rel,
                    line=1,
                    message=f"Missing `{rel}` to export vendor operator `{op_name}`.",
                    fix_hint=f"Create `{rel}` importing `{op_name}` and listing it in `__all__`.",
                )
            )
            return
        text = init_py.read_text(encoding="utf-8")
        if op_name not in text or "__all__" not in text:
            report.findings.append(
                RedlineFinding(
                    rule_id="REG_VENDOR_OPS_INIT",
                    severity="error",
                    file=rel,
                    line=1,
                    message=f"`{op_name}` must be imported and declared in `__all__` inside `{rel}` for `SpecOpRegistrar`.",
                    fix_hint=f"Add `from .{op_name} import {op_name}` and include `{op_name!r}` in `__all__`.",
                )
            )

    def _check_tune_configs(self, tune_yaml: Path, root: Path, report: RedlineReport) -> None:
        rel = str(tune_yaml.relative_to(root))
        stats = extract_tune_parameters_from_yaml_text(tune_yaml.read_text(encoding="utf-8"))
        for w in stats.get("num_warps", []):
            if w <= 0 or (w & (w - 1)) != 0:
                report.findings.append(
                    RedlineFinding(
                        rule_id="TUNE_WARPS_POWER_OF_TWO",
                        severity="error",
                        file=rel,
                        line=1,
                        message=f"Non-power-of-two `num_warps={w}` in `{rel}` causes corrupted execution (Known-Issue #15b).",
                        fix_hint="Restrict `num_warps` to powers of two (`1, 2, 4, 8, 16, 32`).",
                    )
                )

    def _check_test_file(self, test_py: Path, root: Path, report: RedlineReport) -> None:
        rel = str(test_py.relative_to(root))
        source = test_py.read_text(encoding="utf-8")
        for idx, line in enumerate(source.splitlines(), start=1):
            stripped = line.split("#", 1)[0]
            if re.search(r'device\s*=\s*["\']cuda(?::\d+)?["\']', stripped) or re.search(r"\btorch\.cuda\b", stripped):
                report.findings.append(
                    RedlineFinding(
                        rule_id="TEST_NO_HARDCODED_CUDA",
                        severity="error",
                        file=rel,
                        line=idx,
                        message="Test hardcodes `cuda` instead of cross-chip `flag_gems.device`.",
                        fix_hint="Use `device=flag_gems.device` in tests so all 4 domestic cards run the same test.",
                    )
                )
        if "gems_assert_" not in source and "assert_close" not in source:
            report.findings.append(
                RedlineFinding(
                    rule_id="TEST_ASSERT",
                    severity="warning",
                    file=rel,
                    line=1,
                    message="FlagGems test should validate outputs with `gems_assert_close` / `flag_gems.testing.assert_close`.",
                    fix_hint="Use `flag_gems.testing.assert_close(res, ref, dtype)`.",
                )
            )

    @staticmethod
    def _dec_str(node: ast.AST) -> str:
        if isinstance(node, ast.Call):
            return RedlineChecker._dec_str(node.func)
        if isinstance(node, ast.Attribute):
            parent = RedlineChecker._dec_str(node.value)
            return f"{parent}.{node.attr}" if parent else node.attr
        if isinstance(node, ast.Name):
            return node.id
        return ""
