---
type: Concept
title: Ascend 910B2/910B3 硬件规格
description: "Ascend 910B2/910B3 的核架构、Grid 和编译选项；910B2 的 UB/L1 接口预算、L2 容量及命中率、标量 DCache 和 HBM 读写带宽实测。"
tags: [task.lookup, topic.programming_model.execution_unit.cube, topic.programming_model.execution_unit.vector, topic.programming_model.execution_unit.scalar, topic.implementation.memory_management]
status: stable
sources:
- resource: https://gitcode.com/Ascend/triton-ascend/blob/c22984baa55e1506eadd7c72955d9bf669b1c959/third_party/ascend/backend/runtime/cv_autotune/hardware_consts.py
  role: implementation
created_at: '2026-08-12T00:00:00Z'
updated_at: "2026-11-30T02:33:56Z"
platforms: [a2, a3]
---
# Ascend 910B2/910B3 硬件规格

## 核心架构

每个 Ascend AI Core 包含两个独立的计算单元：

| 单元 | 用途 | 操作 |
|------|------|------|
| **Cube** | 矩阵乘法/GEMM | `tl.dot`、batch matmul、卷积 |
| **Vector** | 逐元素/归一化 | `tl.exp`、`tl.sum`、算术、LayerNorm |

二者可通过 `dl.async_task` 在同一 AI Core 内并发执行。

## Grid 语义：物理核绑定

Ascend Grid 与 GPU CUDA Grid 有根本区别：

| 维度 | CUDA/GPU | Ascend |
|------|----------|--------|
| Grid 含义 | 逻辑任务维度 | 物理核组 |
| 硬件映射 | 驱动自动映射 | 必须匹配物理拓扑 |
| Grid 大小上限 | 极大（百万级 block） | ≤ AI Core 总数 |
| 2D Grid | 逻辑 (rows × cols) | 须匹配物理拓扑 |
| 单 kernel 上限 | 平台相关 | ≤ 65535 |

**关键含义**：不能启动超过物理 AI Core 数的 grid block，否则需 `TRITON_ALL_BLOCKS_PARALLEL` 环境变量或多轮调度。

## 内存层次

| 层级 | 大小 | 延迟 | 用途 |
|------|------|------|------|
| **UB (L0)** | 192KB / Core | 极低 | tile 数据、寄存器溢出 |
| **L1** | 910B2 实测 512 KiB / AIC | 低 | Cube 本地分块 |
| **L2** | 910B2 接口报告 192 MiB（201326592 字节） | 中 | 全局缓存、多核复用 |
| **HBM (GM)** | 64GB (910B3) | 高 | 全局内存 (~1.8TB/s 带宽) |

### Ascend910B2 的板上读数

以下记录来自 Ascend910B2 单 die、CANN 9.1.0。tiling 按 `GetCoreMemSize` 的返回值分配。UB 的配置值与单个 `InitBuffer` 的可写上界都是 196608 B，接口返回 **196352 B**；L1 两者均为 524288 B，接口返回 **524032 B**。在单缓冲上界再加 32 B，UB 和 L1 探针分别报 507035 和 507015。

| 测量 | 观测条件与结果 |
|---|---|
| L2 容量与命中率 | 接口和平台配置均给出 192 MiB。以 128 B 为单位顺序读同一工作集，第 2～4 遍的命中率在 160 MiB 时为 100%，在 192 MiB 时约 69%，224 MiB 时约 21%，256 MiB 时降至约零。 |
| 标量 DCache | 单 AIV 以 64 B 步幅读取 GM。每次访问的系统计数器开销在 4～16 KiB 时为 0.285～0.296 tick，20 KiB 时升至 2.82。冷读的步幅扫描在 64 B 后趋平，两项分别支持约 16 KiB 的有效容量和 64 B 的缓存行。 |
| GM 持续带宽 | 48 个 AIV，每核使用独立的 32 MiB 区间，单次搬运 128 KiB。读、写、拷贝分别为 **1.537、1.495、1.258 TB/s**，拷贝按读写总字节计。数字只对应本次访问方式，用作同类负载的对照。 |

**910B2 读数复核（CANN 9.1.0）**

- L2：同一进程读得 `GetCurNpuArch() = 2201`、`GetCoreMemSize(L2) = 201326592`。单 AIV 以 64 KiB 块顺序读同一段 GM 四遍；用 msprof 的 L2Cache 指标对后三遍计命中，以 `3 × 工作集字节数 / 128` 作分母。160 MiB 时为 100%；192 MiB 三次为 68.75%、69.79%、69.79%；224 MiB 为 21.43%、21.43%、20.54%；256 MiB 均为 0.00%（百分数取两位小数）。
- 标量 DCache：每点约 65536 次访问，5 次启动取中位数并核对 checksum。16 KiB 为 65536 次 / 19391 个系统计数 tick；20 KiB 为 65280 次 / 183815 tick。
- GM：48 核，每核在自己的 32 MiB 区间循环搬运 4000 次，每次 128 KiB。用 aclrtEvent 包围一次 kernel，以搬运字节数除以耗时。三组最短耗时对应的读带宽为 1537.2 / 1536.8 / 1534.3 GB/s，写为 1494.9 / 1494.7 / 1494.8 GB/s，拷贝为 1257.3 / 1257.6 / 1255.2 GB/s。拷贝的分子合计双向字节；表中 TB/s 为十进制。

B3 的容量与带宽需按该目标单独核对。

## 编译选项

编译 Triton-Ascend kernel 时的关键选项：

- `TRITON_ALL_BLOCKS_PARALLEL=1` — 绕过 grid 核数限制（生产环境不推荐）
- `ASCEND_LAUNCH_BLOCKING=1` — 同步启动，便于调试
- `TRITON_CACHE_DIR` — autotune 缓存目录
