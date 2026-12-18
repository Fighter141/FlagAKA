"""Admits general compiler/runtime anti-strategies surfaced from Round-1 Ascend 910C traces into GPU-Wiki & Skills."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flag_aka import GPU_WIKI_DIR, SKILLS_DIR
from flag_aka.extractors.chip_knowledge import build_anti_strategy
from flag_aka.knowledge.flywheel import LocalWikiGate, SkillDistiller


def main() -> None:
    rec_shmem = build_anti_strategy(
        record_id="ascend.ascend910c.triton.any.pitfalls.flagtree35-for-range-tle-shmem",
        vendor="ascend",
        arch="ascend910c",
        architectures=["ascend910b", "ascend910c"],
        product="ascend910c",
        operator_family="any",
        operators=["any"],
        workload_family="misc",
        trap_title="FlagTree 3.5.1 dynamic `for ... in range(...)` inside `@triton.jit` crashes with `No module named 'shmem'`",
        target_label="Huawei Ascend 910B/910C (FlagTree 3.5.1 / CANN 9.0)",
        statement=(
            "In FlagTree 0.6.0+ascend (Triton 3.5.1), any non-static `for ... in range(...)` or `tl.range(...)` loop "
            "inside `@triton.jit` (including calling existing helpers like `chunk_backward` that contain `for _ in range(...)`) "
            "executes `code_generator.py:1197` (`import triton.experimental.tle`), crashing compilation with "
            "`ModuleNotFoundError: No module named 'shmem'`."
        ),
        attempted="Writing `for start in range(0, width, BLOCK):` inside `@triton.jit` reduction or copy kernels.",
        verdict="api-limitation",
        lesson=(
            "Avoid dynamic `for ... in range(...)` inside `@triton.jit` on FlagTree 3.5.1 Ascend (and do not delegate to "
            "`chunk_backward`). Instead map tiles across the 1D/2D launch grid (`pid0 = tl.program_id(0)`, `pid1 = tl.program_id(1)`) "
            "using loop-free per-tile loads/stores (or `tl.atomic_add` / two-stage grid reduction, or `tl.static_range(...)` for "
            "small compile-time rank loops). Also never mark runtime element count `numel` as `tl.constexpr`."
        ),
        condition={"toolchain": "flagtree-0.6.0+ascend-triton-3.5.1-cann-9.0"},
        mechanism=(
            "`triton.spec.ascend.compiler.code_generator.visit_For` returns early for `tl.static_range`, "
            "but for dynamic `range` it unconditionally imports `triton.experimental.tle.language.dsa.ascend.communication`, "
            "which imports optional distributed `shmem`."
        ),
        observed="CompilationError: ModuleNotFoundError(\"No module named 'shmem'\") at `for ... in range(...)`",
        snippet=(
            "```python\n"
            "# GOOD: Loop-free grid-tiled kernel (zero `for ... in range(...)`, runtime `numel`)\n"
            "@libentry()\n"
            "@triton.jit\n"
            "def grid_copy_or_scatter_kernel(src_ptr, dst_ptr, numel, BLOCK: tl.constexpr):\n"
            "    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n"
            "    mask = offs < numel\n"
            "    tl.store(dst_ptr + offs, tl.load(src_ptr + offs, mask=mask, other=0), mask=mask)\n"
            "```"
        ),
        tags=["ascend", "flagtree-3.5", "shmem", "loop-free-grid", "empirical-pitfall"],
        raw_source="campaign:aten5_20261217_180204:round1_compiler_traceback",
    )
    rec_shmem["evidence"]["raw"]["seed"] = "flag-aka-flywheel-mined"

    rec_neg_ctx = build_anti_strategy(
        record_id="ascend.ascend910c.triton.any.pitfalls.autograd-view-normalized-ctx",
        vendor="ascend",
        arch="ascend910c",
        architectures=["ascend910b", "ascend910c"],
        product="ascend910c",
        operator_family="any",
        operators=["any"],
        workload_family="misc",
        trap_title="Differentiable ATen view `autograd.Function` saving un-normalized negative indices on `ctx`",
        target_label="Huawei Ascend 910B/910C (PyTorch 2.10 + FlagGems)",
        statement=(
            "When wrapping an ATen view operator in `torch.autograd.Function` with a `@triton.jit` backward kernel, "
            "saving raw negative `dim` or negative slice `start` (including 0-d Tensor `start`) on `ctx` causes "
            "misaligned pointer arithmetic in the Triton backward kernel."
        ),
        attempted="Saving raw `ctx.start = start` before normalizing `if start < 0: start += dim_size`.",
        verdict="accuracy-gate/ceiling",
        lesson=(
            "Normalize `dim %= ndim` and `start = start + dim_size if start < 0 else start` (converting 0-d Tensor indices "
            "beforehand) BEFORE saving metadata onto `ctx` for the Triton backward kernel."
        ),
        condition={"toolchain": "flaggems-ascend-triton"},
        mechanism="Triton linear offset formulas (`row * dim_size * inner + start * inner + within`) assume `0 <= start <= dim_size`.",
        observed="AssertionError: backward gradient max abs diff > tol when negative Tensor index is passed.",
        snippet=(
            "```python\n"
            "dim = dim % ndim\n"
            "start_val = int(start) + (inp.shape[dim] if int(start) < 0 else 0)\n"
            "ctx.dim = dim\n"
            "ctx.start = start_val\n"
            "```"
        ),
        tags=["ascend", "autograd-view", "negative-index", "empirical-pitfall"],
        raw_source="campaign:aten5_20261217_180204:round1_holdout_audit",
    )
    rec_neg_ctx["evidence"]["raw"]["seed"] = "flag-aka-flywheel-mined"

    candidates = [
        (rec_shmem, {"verified_commit": "round1_empirical_verified", "hidden_generalization_passed": True}),
        (rec_neg_ctx, {"verified_commit": "round1_empirical_verified", "hidden_generalization_passed": True}),
    ]
    gate = LocalWikiGate(wiki_root=GPU_WIKI_DIR)
    report = gate.admit(candidates)
    distilled = SkillDistiller(wiki_root=GPU_WIKI_DIR, skills_root=SKILLS_DIR).distill_vendor("ascend")
    print(
        json.dumps(
            {
                "admitted": report.admitted_ids,
                "rejected": report.rejected,
                "wiki_gate_rc": report.wiki_gate_rc,
                "distilled": distilled,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if report.wiki_gate_rc != 0 or len(report.admitted_ids) != 2:
        sys.exit(1)


if __name__ == "__main__":
    main()
