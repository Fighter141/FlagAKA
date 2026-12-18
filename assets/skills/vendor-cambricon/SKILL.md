---
name: vendor-cambricon
description: Cambricon MLU590 (_cambricon / mlu / torch_mlu) SIMD NRAM/Cluster hardware limits, BangUtils runtime queries, grid bounds, and Triton optimization guidelines extracted from FlagGems and FlagOS-OP.
---

# Cambricon MLU (`_cambricon` / `mlu`) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_cambricon/`
- **PyTorch Device & Dispatch**: `import torch_mlu`, `flag_gems.device == "mlu"`, `device_query_cmd="cnmon"`, Worker isolation via `MLU_VISIBLE_DEVICES`.
- **Dispatch Keys**: `PrivateUse1` + `AutogradPrivateUse1` (same paired PrivateUse1 dispatch architecture as `torch_npu`).
- **Disabled Capabilities**: `fp64_enabled=False` (always upcast reference checks to CPU FP32/FP64 via `to_reference`, never allocate `torch.float64` tensors on `"mlu"`!).

## 2. MLU SIMD / Cluster / NRAM Hardware Constraints
Unlike SIMT GPUs, Cambricon MLU organizes execution into **Clusters** and **IPU Cores** with explicit on-chip **NRAM** (Neuron RAM) and **WRAM**:
- **Query Hardware Limits Dynamically (`flag_gems.runtime.backend._cambricon.utils`)**:
  ```python
  from ..utils import (
      MAX_NRAM_SIZE,
      TOTAL_CORE_NUM,
      TOTAL_CLUSTER_NUM,
      MAX_GRID_SIZE_X,
      MAX_GRID_SIZE_Y,
      MAX_GRID_SIZE_Z,
  )
  ```
- **NRAM Capacity Budget**: Total live tile buffers inside a Triton program (`BLOCK_SIZE * sizeof(dtype) * live_tensors`) MUST fit inside `MAX_NRAM_SIZE`. Exceeding `MAX_NRAM_SIZE` causes BANG compilation failure or severe spilling. Size 1D/reduction tiles dynamically against `MAX_NRAM_SIZE`.
- **Grid Dimension Limits & Persistent Scheduling**:
  - Never launch a grid dimension exceeding `MAX_GRID_SIZE_X / Y / Z`.
  - For large reductions or element-wise ops, cap grid launch counts to multiples of `TOTAL_CORE_NUM` using grid-stride loops to eliminate task-dispatch overhead across Clusters.

## 3. Verified Platform Pitfalls (From MLU590 Audits)
1. **Boolean Attention/Reduction Masks**: Passing raw `bool` masks into certain lowered math paths produces `0/1` additive errors (`err ~ 0.19`); explicitly convert boolean masks to additive `-inf` float bias or `tl.where(mask, val, -float("inf"))` in FP32 accumulators.
2. **All-Masked Row Semantics**: Ensure fully masked rows preserve IEEE `NaN` (or explicit `masked_fill`) when matching PyTorch ATen reference semantics.
3. **Mandatory Device Context Guard**: Always launch kernels inside `with torch_device_fn.device(x.device):`.

## 4. Extracted FlagGems `_cambricon` Baseline Statistics
- **Tuned operators in `tune_configs.yaml`**: `63` entries; observed `num_warps=[1, 4, 8]`, `num_stages=[1, 2, 3, 4, 5]`.
- **Blacklisted operators (`op_black_list.yaml`)**: `['allclose', 'concat_and_cache_mla', 'copy_', 'cutlass_scaled_mm', 'geglu', 'grouped_topk', 'isclose', 'masked_scatter', 'masked_scatter_', 'nll_loss2d', 'reciprocal_', 'scaled_dot_product_attention', 'scatter_add_', 'swiglu', 'trace', 'upsample_bicubic2d_aa']`.
- **Bundled helpers (`references/`)**: `mlu_bang_utils.py`, `reduce_utils.py`, `heuristics_config_utils.py`, `mlu590.yaml`.

## Auto-Distilled Empirical Rules (Verified via Supervisor & Wiki Gate)

- *(No empirical campaign records distilled yet.)*
