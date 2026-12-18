---
name: vendor-kunlunxin
description: Kunlunxin XPU P800 (_kunlunxin / torch_xmlir / xpu) Triton adaptation rules, XMLIR lowering constraints, tl.sum tail-mask bug workaround, and autotune guardrails extracted from FlagGems and FlagOS-OP.
---

# Kunlunxin XPU P800 (`_kunlunxin` / XMLIR) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_kunlunxin/`
- **PyTorch Stack**: `torch_xmlir` maps XPU devices onto the `"cuda"` device type (`flag_gems.device == "cuda"`, `GEMS_VENDOR=kunlunxin`, `device_query_cmd="xpu-smi"`).
- **Worker Isolation**: Set both `XPU_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` consistently; verify card health via `xpu-smi` before benchmarking to avoid cards with historical `KL_XID_KERNEL_EXCEPTION` / `noc idle timeout`.
- **Triton Extra Libdevice**: `triton.language.extra.xpu.libdevice` (`triton_extra_name="xpu"`). NEVER import `triton.language.extra.xpu` at top-level module scope where non-Kunlunxin vendor discovery could trigger `ModuleNotFoundError`; scope it strictly inside `_kunlunxin/ops/`.
- **Disabled Capabilities**: `fp64_enabled=False`, `fp8_enabled=False`. Native NVIDIA PTX / `nvcc` binaries cannot run on XPU (`invalid device function`); use pure Triton -> XMLIR lowering.

## 2. Verified Hardware & Compiler Traps (From P800 Real-Silicon Audits)
1. **CRITICAL: Tail-Block Masked Load + `tl.sum` Reduction Corruption (FlagOS-OP Known-Issue #15a)**:
   - When reduction length `N` is NOT an exact multiple of `BLOCK_N`, masked `tl.load(..., mask=mask, other=0.0)` (and even explicit `tl.where(mask, x, 0.0)`) corrupts `tl.sum` on XPU (`tl.max` is unaffected, `tl.sum` outputs `inf` or large error on `N=3072, 5000, 5120`)!
   - **Mandatory Workaround**: For `tl.sum` reductions (e.g. `softmax`, `layernorm`, `sum`), either pad the reduction axis to an exact multiple of `BLOCK_N` in the Host wrapper (using neutral padding such as `0.0` for sum or `-60000.0` before `exp`), or verify non-multiple prime/tail shapes (`3072`, `5000`, `5120`, `4099`) explicitly!
2. **CRITICAL: Autotuner Non-Power-of-2 `num_warps` Hazard (Known-Issue #15b)**:
   - Always restrict `num_warps` in `tune_configs.yaml` to strict powers of 2 (`[2, 4, 8]`) and prefer deterministic heuristic block sizes (`utils/block_size_utils.py`) when autotuning produces non-deterministic best configs.
3. **XMLIR Loop `PtrState` & Runtime `select` Lowering Failure (Known-Issue #17.1 / #17.6)**:
   - Dynamic pointer reassignment or complex runtime `select` predicates on loop bounds inside `@triton.jit` fail XMLIR rewrite with `Could not find PtrState returned by the loop` / `Unsupported select predicate`. Keep pointer arithmetic affine (`base_ptr + pid * stride + tl.arange(...)`) rather than mutating raw pointers across complex conditional branches.
4. **Older xtriton `tanh` Symbol Fallback (Known-Issue #13)**:
   - On older XPU libdevice tables (pre-FlagGems 5.0), fp32 `tanh` mapped to `"Unsupported"` (`ld.lld: undefined symbol: Unsupported`). Writing numerically stable rational/exp forms (`1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)` with clamping for large `|x|`) remains portable across 4.2 and 5.0 stacks.
5. **Compiler `NameError: sys` Error Unmasking (Known-Issue #14)** & **Async Launch Timing Trap (#17.5)**:
   - Ensure `triton.backends` XPU compiler module has `sys` bound so real `elfconv` errors are not swallowed; during latency measurement, synchronize via `torch_device_fn.synchronize()` and never discard unmaterialized async outputs without completion barriers.

## 3. Extracted FlagGems `_kunlunxin` Baseline Statistics
- **Tuned operators in `tune_configs.yaml`**: `54` entries; `BLOCK` ranges `{'BLOCK_M': [8, 16, 32, 64, 128, 256], 'BLOCK_N': [32, 64, 128, 256, 512, 1024], 'BLOCK_K': [32, 64, 128], 'BLOCK_SIZE_M': [32, 64, 128], 'BLOCK_SIZE_N': [32, 64, 128, 256], 'BLOCK_SIZE_K': [32, 64]}`.
- **Currently blacklisted ops (`op_black_list.yaml`)**: `['conv1d', 'geglu', 'grouped_topk', 'masked_scatter', 'masked_scatter_', 'moe_sum', 'nll_loss2d', 'per_token_group_quant_fp8', 'reglu', 'scaled_softmax', 'swiglu', 'topk_softmax']` (prime candidates for targeted redesign + self-building Wiki distillation).
- **Bundled helpers (`references/`)**: `block_size_utils.py`, `bf16_fast_store.py`, `codegen_config_utils.py`, `core_shapes.yaml`, `p800-kunlunxin.yaml`.

## Auto-Distilled Empirical Rules (Verified via Supervisor & Wiki Gate)

- *(No empirical campaign records distilled yet.)*
