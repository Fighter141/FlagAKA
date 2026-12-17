"""Exports the 5 Referee-verified Ascend910C winning implementations into `flag-aka-kernels`."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flag_aka.exporter.kernel_repo import KernelRepoExporter

RESULTS_DIR = ROOT / "benchmarks" / "results" / "aten5_20261217_191733"
KERNEL_REPO = ROOT / "flag-aka-kernels"

STANDALONE_SHIM = '''try:
    from flag_gems.utils import libentry as _libentry
except Exception:
    def _libentry():
        def _decorator(fn):
            return fn
        return _decorator

from flag_kernels.utils.device_target import device_context as _device_context
'''


def _adapt_for_standalone_package(src_code: str, op_key: str) -> str:
    code = src_code
    # Replace flag_gems device/libentry imports with standalone-compatible shim
    code = re.sub(r"^from flag_gems\.runtime import torch_device_fn\s*$", "", code, flags=re.M)
    code = re.sub(r"^from flag_gems\.utils import libentry\s*$", "", code, flags=re.M)
    code = re.sub(r"^from flag_gems\.utils import triton_lang_extension as ext\s*$", "", code, flags=re.M)
    code = code.replace("@libentry()", "@_libentry()")
    code = code.replace("torch_device_fn.device(", "_device_context(")
    code = code.replace("ext.program_id(", "tl.program_id(")

    # Inject shim right after `import triton.language as tl`
    code = code.replace(
        "import triton.language as tl\n",
        "import triton.language as tl\n\n" + STANDALONE_SHIM + "\n",
        1,
    )

    # Prefix all @triton.jit entry points with `flag_aka_`
    code = KernelRepoExporter.ensure_flag_aka_kernel_prefix(code)

    if op_key == "narrow" and "def narrow_tensor" not in code:
        code = code.rstrip() + "\n\n\ndef narrow_tensor(self, dim, start, length):\n    return narrow(self, dim, start, length)\n"
    elif op_key == "bitwise_and":
        if "def and_tensor" not in code:
            code = (
                code.rstrip()
                + "\n\n\ndef and_tensor(self, other):\n    return __and__(self, other)\n\n\n"
                + "def and_scalar(self, other):\n    return __and__(self, other)\n"
            )
    return code.strip() + "\n"


def main() -> None:
    summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
    exporter = KernelRepoExporter(KERNEL_REPO)

    mapping = [
        ("aten.broadcast_to", "broadcast_to", "broadcast_to/src/flag_gems/ops/broadcast_to.py"),
        ("aten.split_with_sizes", "split_with_sizes", "split_with_sizes/src/flag_gems/ops/split_with_sizes.py"),
        ("aten.narrow", "narrow", "narrow/src/flag_gems/ops/narrow.py"),
        ("aten.broadcast_tensors", "broadcast_tensors", "broadcast_tensors/src/flag_gems/ops/broadcast_tensors.py"),
        ("aten.__and__", "bitwise_and", "and/src/flag_gems/ops/__and__.py"),
    ]

    exported = []
    for aten_id, repo_op, rel_src in mapping:
        src_path = RESULTS_DIR / "winning_implementations" / rel_src
        raw = src_path.read_text(encoding="utf-8")
        adapted = _adapt_for_standalone_package(raw, repo_op)
        fa = summary["operators"][aten_id]["flag_aka"]
        prov = {
            "aten_operator": aten_id,
            "target_vendor": "ascend",
            "target_arch": "ascend910c",
            "verified_hardware": "Huawei Ascend 910C (Ascend910_9382, CANN 9.0.0, PyTorch 2.10, Triton 3.5.1)",
            "generator_agent": "FlagAKA + Codex (gpt-6.3-astra)",
            "benchmark_run_id": summary["run_id"],
            "promoted_lineage": fa["promoted_lineage"],
            "promoted_commit_sha": fa["promoted_commit_sha"],
            "dev_passed": True,
            "holdout_passed": True,
            "redline_passed": True,
            "autograd_warning_free": True,
        }
        out_dir = exporter.export_target_module(
            vendor="ascend",
            operator=repo_op,
            arch="ascend910c",
            module_files={"__init__.py": adapted},
            provenance=prov,
        )
        exported.append(str(out_dir.relative_to(KERNEL_REPO)))

    print(json.dumps({"exported_targets": exported}, indent=2))


if __name__ == "__main__":
    main()
