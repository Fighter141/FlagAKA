---
name: flaggems-delivery-standard
description: Pure-local FlagGems & FlagOS-OP operator delivery standard, multi-backend file layout, cross-chip device context contract, and 31-rule structural PR redlines (cloud MCP free).
---

# FlagGems & FlagOS-OP Multi-Chip Operator Delivery Standard

This skill defines the **mandatory local delivery contract and acceptance redlines** for generating or optimizing FlagGems Triton operators across the 4 target domestic accelerators (`ascend`, `kunlunxin`, `cambricon`, `thead`). All cloud MCP dependencies have been stripped.

## 1. Cross-Chip Runtime & Zero-`torch.cuda` Redlines (CRITICAL)

1. **NEVER hardcode `torch.cuda` or `device="cuda"` or `x.is_cuda`**:
   - Independent device backends (`ascend` -> `torch.npu`, `cambricon` -> `torch.mlu`) will crash immediately, and cross-chip guards (`x.device.type != flag_gems.device`) will reject tensors.
   - Always obtain the active device abstraction from `flag_gems.runtime`:
     ```python
     import flag_gems
     from flag_gems.runtime import torch_device_fn
     ```
2. **MANDATORY `with torch_device_fn.device(x.device):` around EVERY Triton kernel launch**:
   - Real-hardware verified trap (FlagOS-OP Known-Issue #11): launching a `@triton.jit` kernel without `with torch_device_fn.device(x.device):` compiles on the first call and **silently becomes a no-op returning uninitialized memory on all subsequent calls**!
   - Correct launch pattern:
     ```python
     with torch_device_fn.device(x.device):
         my_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
     ```
3. **Pre-filled Sentinel Verification**:
   - Every kernel-level test MUST allocate output buffers pre-filled with a sentinel value (e.g. `torch.full_like(..., float("nan"))` or `-12345.0`) on a second launch to deterministically catch silent no-op / unwritten `out=` bugs.

## 2. Target File Placement & Registration Contract

Organize deliverables strictly according to FlagGems multi-backend conventions (never deliver a standalone loose script):

### Mode A: Domestic Vendor Backend Specialization (Default for chip adaptation)
Place vendor-customized code and tuning configurations under `src/flag_gems/runtime/backend/_<vendor>/`:
```text
src/flag_gems/runtime/backend/_<vendor>/
├── __init__.py                  # VendorDescriptor & CUSTOMIZED_UNUSED_OPS
├── tune_configs.yaml            # Vendor-specific @libtuner / autotune search space
├── heuristics_config_utils.py   # Vendor-specific HEURISTICS_CONFIGS callables
└── ops/
    ├── __init__.py              # Export public operator function in __all__
    └── <op_name>.py             # Operator wrapper + @libentry() @triton.jit kernel
```
- **Prefer config-only specialization first**: If the generic kernel in `src/flag_gems/ops/<op_name>.py` compiles and passes `gems_assert_close` on the target chip, tune `runtime/backend/_<vendor>/tune_configs.yaml` or `heuristics_config_utils.py` before forking `<op_name>.py`.
- **When forking `ops/<op_name>.py`**: Keep the Python function signature 100% identical to the generic FlagGems / PyTorch ATen operator, and export `<op_name>` in `runtime/backend/_<vendor>/ops/__init__.py` (`__all__`). `SpecOpRegistrar` automatically binds declared exports onto `flag_gems`.

### Mode B: Generic / New ATen Operator Integration (`src/flag_gems/ops/` + `_ascend/ops/`)
1. **Critical `GeneralOpRegistrar` Rule (`op_registrar.py`)**:
   - `flag_gems.use_gems()` ONLY registers ATen dispatch keys present in `src/flag_gems/__init__.py` (`_FULL_CONFIG`).
   - If the target ATen operator or any of its overloads (e.g. `<op>.Tensor`, `<op>.Scalar`, `<op>.out`) is NOT yet in `_FULL_CONFIG`, placing a file only in `runtime/backend/_<vendor>/ops/` will NOT intercept PyTorch calls! You MUST register every required ATen overload in `_FULL_CONFIG` AND export the wrapper in `src/flag_gems/ops/__init__.py` (plus `runtime/backend/_<vendor>/ops/__init__.py` if vendor-specialized).
2. **ATen Zero-Copy View vs Compute Operator Contract (`chunk.py` & `squeeze.py` Pattern)**:
   - **Metadata View Operators (`Tensor(a) -> Tensor(a)` or `Tensor(a -> *) -> Tensor(a)[]`)**:
     - Forward MUST be O(1) zero-copy metadata construction via `torch.as_strided(inp, out_shape, out_strides, storage_offset)` so output tensors share `untyped_storage().data_ptr()` with the input. Never allocate/copy forward buffers for an ATen view op, and NEVER call the same `torch.<op>` recursively (`KERNEL_NO_FALLBACK`).
     - **Differentiable View + Triton Backward**: Because ATen view ops often lack a separate `aten::<op>_backward` schema, overriding only the device key drops or deprecates autograd (`VariableFallbackKernel` warning) and falls back to native C++ backward. Follow `flag_gems/ops/chunk.py`:
       - When `torch.is_grad_enabled()` and any input `requires_grad`, route through a `torch.autograd.Function` whose `forward` creates `as_strided` views on **`inp.detach()`** (detaching avoids PyTorch's `"Attempted to make a tensor into a differentiable view"` error while preserving exact storage aliasing!), and whose `backward` launches a **`@libentry() @triton.jit` backward kernel** inside `with torch_device_fn.device(...):` (materialize zero grads for `None` unused outputs and guard `0`-element tensors).
       - In `_FULL_CONFIG`, pair the device registration with `((AUTOGRAD_BACKEND_DISPATCH_KEY, wrapper_fn),)` so backend autograd (`AutogradPrivateUse1` on Ascend) invokes your wrapper without hijacking CPU tensors.
   - **Element-wise / Bitwise / Dunder Compute Operators**:
     - Provide a flat 1-D `@libentry() @triton.jit` fast path for same-shape, same-dtype, contiguous tensors on `x.device.type == flag_gems.device` (NEVER gate with `x.is_cuda`, which is `False` on `npu`/`mlu`!), wrapped in `with torch_device_fn.device(x.device):`, and delegate general broadcast / strided / mixed-dtype cases to `@pointwise_dynamic(...)`.
3. Register in 3 places consistently:
   - `src/flag_gems/ops/__init__.py` (alphabetical order in imports and `__all__`)
   - `src/flag_gems/__init__.py` (`_FULL_CONFIG`, including all active ATen overloads such as `.Tensor` / `.Scalar`)
   - Operator YAML manifest (`operators.yaml`)
4. Add accuracy test (`tests/test_<op>_ops.py` using `to_reference()` + `gems_assert_close` / `gems_assert_equal` inside `with flag_gems.use_gems():`) and benchmark.

## 3. Extracted Domestic Backend Inventory (From Local `FlagGems` Checkout)

| Target Backend | `device_name` | Existing Custom Ops | Tuned Config Entries | Observed `num_warps` / `num_stages` | Local Golden Samples (`assets/reference_samples/<vendor>/`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
| `ascend` (`_ascend`) | `npu` | 496 | 65 | `[2, 4, 8]` / `[1, 3]` | `rms_norm.py`, `layernorm.py`, `softmax.py`, `silu.py` |
| `kunlunxin` (`_kunlunxin`) | `cuda` | 814 | 54 | `[2, 4, 8]` / `[1, 2, 3, 4, 5]` | `rms_norm.py`, `layernorm.py`, `softmax.py`, `silu.py` |
| `cambricon` (`_cambricon`) | `mlu` | 247 | 63 | `[1, 4, 8]` / `[1, 2, 3, 4, 5]` | `rms_norm.py`, `layernorm.py`, `softmax.py`, `silu.py` |
| `thead` (`_thead`) | `cuda` | 103 | 61 | `[1, 2, 4, 8]` / `[1, 2, 3, 4, 5, 8]` | `layernorm.py`, `mm.py`, `addmm.py`, `bmm.py` |

## 4. Structural Acceptance Redlines (31 Automated Checks)

Every candidate commit submitted to `Supervisor` is audited against these FlagGems structural rules:

| Category | Rule ID | Requirement |
| :--- | :--- | :--- |
| `Kernel` | `KERNEL_HEADER` | KernelGen 首行 |
| `Kernel` | `KERNEL_NO_PRINT` | 无 print() |
| `Kernel` | `KERNEL_NO_DUP_FUNC` | 无重复函数 |
| `Kernel` | `KERNEL_NO_FALLBACK` | 无 torch.op() 递归 |
| `Kernel` | `KERNEL_NO_PRIVATE_API` | 无 torch._xxx |
| `Kernel` | `KERNEL_NO_IS_CUDA` | 禁止 is_cuda，用 flag_gems.device |
| `Kernel` | `KERNEL_AUTOTUNE_CONFIG` | autotune config 不硬编码 |
| `Kernel` | `KERNEL_LOGGER_FORMAT` | logger 须用 "GEMS OP_NAME" 格式 |
| `注册` | `REG_OPS_INIT` | ops/__init__.py 注册 + 字母序 |
| `注册` | `REG_FULL_CONFIG` | _FULL_CONFIG 正确注册 |
| `注册` | `REG_YAML_COMPLETE` | yaml 字段完整 |
| `注册` | `REG_YAML_UNIQUE` | yaml id 不重复 |
| `注册` | `REG_CONSISTENCY` | yaml ↔ _FULL_CONFIG 一致 |
| `测试` | `TEST_MARK` | mark 与 yaml id 一致 |
| `测试` | `TEST_IMPORT` | 相对导入 |
| `测试` | `TEST_ASSERT` | 使用 gems_assert_close/equal |
| `测试` | `TEST_NO_RTOL` | 无 rtol 参数 |
| `测试` | `TEST_NO_PRINT` | 无 print() |
| `测试` | `TEST_TO_REFERENCE` | ref 计算须用 to_reference() |
| `Bench` | `BENCH_MARK` | mark 与 yaml id 一致 |
| `Bench` | `BENCH_OP_NAME` | op_name 与 yaml id 一致 |
| `Bench` | `BENCH_CLASS` | 使用标准封装类 |
| `Bench` | `BENCH_DTYPE` | dtype 用常量或加注释 |
| `Bench` | `BENCH_FAIRNESS` | torch/gems 测量范围一致 |
| `跨文件` | `DTYPE_HARDCODE` | dtype 硬编码无注释 |
| `跨文件` | `SINGLE_OP` | 单算子 PR |
| `跨文件` | `GIT_COAUTHOR` | 无 Co-Authored-By |
| `跨文件` | `HYPERPARAMS` | 魔法数字须有注释 |
| `跨文件` | `CODE_QUALITY` | 行长/尾空白/EOF |
| `完整性` | `TEST_EXISTS` | 注册算子必须有 test 文件 |
| `完整性` | `BENCH_EXISTS` | 注册算子必须有 benchmark 文件 |

## 5. Bundled Offline Reference Files
- `references/structural_redlines.json` — Machine-readable redline definitions
- `references/review-rules-structural.md` — Positive/negative examples for all structural rules
- `references/registration-patterns.md` — Exact 3-point & vendor-backend registration examples
- `references/test-patterns.md` & `references/benchmark-patterns.md` — `to_reference` / `gems_assert_close` & cold-cache isolated benchmark standards
- `references/local-kernelgen-specialize-for-flaggems.md` & `references/local-kernelgen-optimize-for-flaggems.md` — Cloud-free specialization & optimization workflows
- `references/device_profiles/` — Extracted FlagOS-OP profiles: `ascend910.yaml, p800-kunlunxin.yaml, mlu590.yaml, thead-ppu.yaml`
