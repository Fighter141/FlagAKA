---
name: vendor-thead
description: Alibaba T-Head Zhenwu PPU (_thead / ppu / ZW810E / ZWM890P) SAIL CUDA-compatible runtime rules, AIU/TLE Triton extensions, ordinal isolation, and GEMM/Attention tuning rules extracted from FlagGems, atrex-kernels, AKA, and FlagOS-OP.
---

# T-Head Zhenwu PPU (`_thead` / `ppu` / ZW810E & ZWM890P) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_thead/` (`vendor_name="thead"`).
- **Detection & Environment**: Activated via `GEMS_VENDOR=thead` or `PPU_SDK` environment variable (`device_query_cmd="ppu-smi"`).
- **PyTorch Interface**: Uses SAIL CUDA-compatible stack (`flag_gems.device == "cuda"`), Worker isolation via `CUDA_VISIBLE_DEVICES`.
- **Ordinal Discipline (FlagOS-OP `thead-ppu.yaml` audit)**: When `CUDA_VISIBLE_DEVICES` is exported by the isolated Worker (e.g. `CUDA_VISIBLE_DEVICES=6`), inside the worker process the device ordinal is remapped to logical `cuda:0` (`torch_device_fn.current_device()`). Never hardcode physical ordinals like `cuda:6` inside operator or test code!
- **Dispatch Key Quirk**: Register base `CUDA` alongside `AutogradCUDA` when testing custom ATen overrides (`AutogradCUDA` alone receives zero hits under `torch.inference_mode()`).

## 2. Architecture & Compiler Optimization Guidelines
- **Triton & TLE Support**: Supports Triton 2.3.x - 3.4.x with AIU Tensor Core extensions and `tle_enabled=True` (Triton Language Extension).
- **Runtime `sm_89` Masquerade Caveat**: On some SAIL builds, `get_device_capability()` reports `8.9` (`sm_89`), **but PPU is NOT NVIDIA Ada silicon**—do not apply NVIDIA Ada-specific PTX assembly or assume Ada L2/shared-memory capacities; rely on `_thead/tune_configs.yaml`, `mm_ppu_expand.yaml`, and measured ACU / cold-cache profiling.
- **Hot-Path Synchronization Rule (AKA PPU Profiling Guide)**: Never call `.cpu()`, `.item()`, `.tolist()`, or device `synchronize()` inside the operator's hot `forward()` path (D2H sync adds a 500+ us wall-clock floor on PPU). Keep all launch geometry calculations on Host metadata (`x.shape`, `x.stride()`).
- **Always Wrap Kernel Launch**: `with torch_device_fn.device(x.device):`.

## 3. Extracted Ecosystem Baseline
- **FlagGems `_thead` tuned operators**: `61` entries; `num_warps=[1, 2, 4, 8]`, `num_stages=[1, 2, 3, 4, 5, 8]`.
- **ATREX reference PPU kernels (`alibaba-atrex-kernels/src/ppu/`)**: `['flash_attn']`.
- **Bundled references (`references/`)**: `README.md`, `heuristics_config_utils.py`, `general_ops_thead_expand.yaml`, `mm_ppu_expand.yaml`, `thead-ppu.yaml`.

## Auto-Distilled Empirical Rules (Verified via Supervisor & Wiki Gate)

- *(No empirical campaign records distilled yet.)*
