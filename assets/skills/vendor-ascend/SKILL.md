---
name: vendor-ascend
description: Huawei Ascend NPU (npu / _ascend / triton-ascend) hardware constraints, Cube/Vector memory hierarchy budget, BiShengIR/HiVM compiler guardrails, and FlagGems integration rules extracted from CANNBot, MindSpore AKG, FlagOS-OP, and FlagGems.
---

# Huawei Ascend NPU (`_ascend` / `npu`) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_ascend/` (Atlas A2/A3 baseline `910B`/`910_93*` in `ops/`; Atlas A5 `950` specialization in `a5/ops/`).
- **PyTorch Device & Dispatch**: `import torch_npu`, `flag_gems.device == "npu"`, Worker isolation via `ASCEND_RT_VISIBLE_DEVICES`.
- **ATen Dispatch & Differentiable View Quirk (`torch_npu` `PrivateUse1` + `AutogradPrivateUse1`)**:
  - `GeneralOpRegistrar` only binds ATen keys listed in `flag_gems._FULL_CONFIG` (including explicit overloads like `.Tensor` and `.Scalar`).
  - For ATen view operators (`Tensor(a)` storage aliasing), forward MUST return zero-copy `torch.as_strided` views; to execute a Triton backward kernel on NPU without triggering `VariableFallbackKernel` warnings or `"Attempted to make a tensor into a differentiable view"`, wrap `inp.detach()` view construction inside `torch.autograd.Function` and register `((AUTOGRAD_BACKEND_DISPATCH_KEY, wrapper_fn),)` in `_FULL_CONFIG` (`AutogradPrivateUse1`, leaving CPU autograd untouched).
- **Launch Guard**: Always wrap EVERY direct `@triton.jit` kernel launch in `with torch_device_fn.device(x.device):`, and never gate fast 1-D contiguous paths on `x.is_cuda` (use `x.device.type == flag_gems.device`).
- **Disabled Hardware Dtypes (`kb-apis-data_type_matrix.md`)**:
  - `VendorDescriptor`: `fp64_enabled=False`, `fp8_enabled=False`, `complex_enabled=False`.
  - **Unsigned Integer Hardware Restriction**: Ascend BiShengIR/HiVM hardware-rejects `tl.uint8`, `tl.uint16`, `tl.uint32`, `tl.uint64` in `tl.load`/`tl.store` (only signed `int8/16/32/64` and `bool` are natively supported). Whenever an integer or bitwise operator receives `torch.uint8` tensors on NPU, reinterpret `x.view(torch.int8)` on Host before launching the Triton kernel (or `@pointwise_dynamic` kernel) and `.view(torch.uint8)` the result tensor back.
  - **NPU Tensor Factory Quirk**: `aclnnArange` on NPU does not support `int8`/`uint8`/`int16` outputs directly; allocate via `torch.empty`/`torch.zeros` or cast from `int32`.

## 2. Cube vs Vector On-Chip Memory Budget (Hard Hardware Limits)
1. **VEC Path (Element-wise / Reduction / Normalization -> Unified Buffer `UB`)**:
   - Formula: `BLOCK_SIZE * sizeof(dtype) * active_live_tensors * multi_buffer_factor (2~3x) <= UB_CAPACITY`.
   - Compiler `auto-multi-buffer` multiplies live buffer footprint by 2-3x, and temporary masks / `tl.where` intermediates consume UB.
   - **Safe VEC Tiling**: Start around `BLOCK_SIZE = 1024 ~ 4096` (or `BLOCK_SIZE` outer + `BLOCK_SIZE_SUB = 1024` inner loop). On `cbuf overflow` / `ub overflow`, halve `BLOCK_SIZE` or split batch axes into the launch grid.
2. **CUBE Path (`tl.dot` / Matmul -> `L0A` / `L0B` / `L0C`, bypasses UB)**:
   - `BLOCK_M * BLOCK_K * sizeof(A) <= L0A`, `BLOCK_K * BLOCK_N * sizeof(B) <= L0B`, `BLOCK_M * BLOCK_N * sizeof(acc) <= L0C`.
   - Always pass an explicit FP32 accumulator: `acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32); acc = tl.dot(a, b, acc=acc)`.
   - Safe starting tile on FP16/BF16: `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` (or `128x128x64` when verified); align K loads to 512B boundaries where possible.
3. **Grid Scheduling**: Bind persistent kernels to physical `CORE_NUM` (`from ..utils import CORE_NUM`) rather than launching tens of thousands of tiny logical blocks.

## 3. BiShengIR / HiVM Compiler Prohibitions & Proven Workarounds
- **NO dynamic `for ... in range(...)` loops on FlagTree 3.5.1**: Dynamic `range(...)` / `tl.range(...)` inside `@triton.jit` triggers `code_generator.py:1197` (`import triton.experimental.tle` -> `No module named 'shmem'`) or `bishengIR` crashes; decompose tiles across the launch grid (`tl.program_id(0)`, `tl.program_id(1)`) or use `tl.static_range(...)` for small compile-time rank loops.
- **NO compound nested boolean masks inside `tl.where`**: Triggers `hivm.hir.vsel: Unsupported op for finding the root alloc`. Convert masks to floating-point multipliers (`a = a * mask_a.to(a.dtype) * mask_b.to(a.dtype)`) or hoist address arithmetic into a dedicated variable (`c_ptrs = ...`) before `tl.store`.
- **Forbidden Python AST constructs inside `@triton.jit`**: No `continue` / `break` / early `return` inside loops (rewrite with `if not cond:`), no `while` loops, no tensor `and`/`or` (use `&`/`|`), no Python slicing `x[1:3]`, and never index scalar `tl.sum` output as `res[0]`.
- **Strided Gather Penalty**: `stride > 1` non-contiguous loads degrade up to 10x+ vs MTE contiguous DMA; normalize/contiguous-reshape on Host when strides are irregular.
- **No PyTorch Fallback Inside Kernel Wrappers**: All math must execute inside `@triton.jit` kernels; Host wrappers may only allocate outputs, query shape/stride metadata, and launch kernels.

## 4. Extracted Ecosystem Coverage
- **FlagGems `_ascend/tune_configs.yaml` tuned ops**: `65` operators; observed `num_warps=[2, 4, 8]`, `num_stages=[1, 3]`.
- **Documented `triton_ascend` API cards (CANNBot)**: `28` APIs (`api, triton.cdiv, triton.jit, triton.language.advance, triton.language.arange, triton.language.atomic_add, triton.language.atomic_max, triton.language.cast, triton.language.cdiv, triton.language.constexpr, triton.language.cumprod, triton.language.cumsum...`).
- **Bundled local references (`references/`)**: `43` AKG Triton-Ascend skills, `8` CANNBot Triton skills, `25` CANNBot knowledge cards.

## Auto-Distilled Empirical Rules (Verified via Supervisor & Wiki Gate)

### Empirical Pitfalls & Guardrails (`anti-strategy`)
- **`ascend.ascend910b.triton.and.pitfalls.noncontig-t-int32-exact-mismatch-24738662`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during and bring-up: [noncontig_t_int32] exact mismatch at [0, 0]: got 0 vs ref 48 — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.broadcast-tensors.pitfalls.required-aten-key-s-broadcast-te-96349126`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during broadcast_tensors bring-up: Required ATen key(s) ['broadcast_tensors'] missing from flag_gems._FULL_ — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.broadcast-to.pitfalls.redline-check-failed-60786ce6`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during broadcast_to bring-up: Redline check failed — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.broadcast-to.pitfalls.the-expanded-size-of-the-tensor-cb6a9993`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during broadcast_to bring-up: The expanded size of the tensor (-1) must match the existing size (4) — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.narrow.pitfalls.required-aten-key-s-narrow-narro-05aa734e`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during narrow bring-up: Required ATen key(s) ['narrow', 'narrow.Tensor'] missing from flag_gems. — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.split-with-sizes.pitfalls.redline-check-failed-6cc0ac42`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during split_with_sizes bring-up: Redline check failed — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.split-with-sizes.pitfalls.required-aten-key-s-split-with-s-ee5c2d97`**: Avoid a verified hardware/compiler trap on Huawei Ascend NPU (昇腾): Empirical pitfall resolved during split_with_sizes bring-up: Required ATen key(s) ['split_with_sizes'] missing from flag_gems._FULL_C — *Lesson*: Resolved on Huawei Ascend NPU (昇腾) by applying verified fix passing both public and hidden shape generalization checks.
- **`ascend.ascend910b.triton.any.pitfalls.autograd-view-normalized-ctx`**: Avoid a verified hardware/compiler trap on Huawei Ascend 910B/910C (PyTorch 2.10 + FlagGems): Differentiable ATen view `autograd.Function` saving un-normalized negative indices on `ctx` — *Lesson*: Normalize `dim %= ndim` and `start = start + dim_size if start < 0 else start` (converting 0-d Tensor indices beforehand) BEFORE saving metadata onto `ctx` for the Triton backward kernel.
- **`ascend.ascend910b.triton.any.pitfalls.flagtree35-for-range-tle-shmem`**: Avoid a verified hardware/compiler trap on Huawei Ascend 910B/910C (FlagTree 3.5.1 / CANN 9.0): FlagTree 3.5.1 dynamic `for ... in range(...)` inside `@triton.jit` crashes with `No module named 'shmem'` — *Lesson*: Avoid dynamic `for ... in range(...)` inside `@triton.jit` on FlagTree 3.5.1 Ascend (and do not delegate to `chunk_backward`). Instead map tiles across the 1D/2D launch grid (`pid0 = tl.program_id(0)`, `pid1 = tl.program_id(1)`) using loop-free per-tile loads/stores (or `tl.atomic_add` / two-stage grid reduction, or `tl.static_range(...)` for small compile-time rank loops). Also never mark runtime element count `numel` as `tl.constexpr`.
