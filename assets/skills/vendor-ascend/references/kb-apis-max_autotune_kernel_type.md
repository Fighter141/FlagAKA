---
type: API
title: max_autotune kernel_type 参数支持矩阵
description: max_autotune 按 kernel_type（cube/mix/vector）划分的调优参数支持矩阵：每个参数的适用范围、默认值与有效值，以及三类算子的参数空间大小差异。
tags: [task.lookup, topic.compilation]
status: stable
sources:
- resource: https://github.com/triton-lang/triton-ascend/blob/ae07d3d13917a53300bb74127604242f7bf02f2e/docs/zh/max_autotune_guide.md
  role: primary
created_at: '2026-11-09T12:33:05Z'
updated_at: '2026-11-09T12:33:05Z'
platforms: [a2, a3, '950']
---

# max_autotune kernel_type 参数支持矩阵

`max_autotune` 通过 `kernel_type` 区分算子类型，每种类型支持不同的调优参数集合。查某个参数
在哪种 kernel 类型下可用时看本卡；展开机制与用法见
[max_autotune](../optimizations/techniques/max_autotune.md)。

| 参数 | cube | mix | vector | 默认值 | 有效值 | 说明 |
|---|:--:|:--:|:--:|---|---|---|
| `num_stages` | 支持 | 支持 | 支持 | `[2]` | `[1, 2]` | pipeline stages 数量 |
| `unit_flag` | 支持 | 支持 | 不支持 | `[False]` | 布尔列表 | Cube 搬出相关同步优化项 |
| `limit_auto_multi_buffer_of_local_buffer` | 支持 | 支持 | 不支持 | `["no-l0c"]` | `["no-limit", "no-l0c"]` | local buffer 自动 multi-buffer 的生效范围 |
| `limit_auto_multi_buffer_only_for_local_buffer` | 不支持 | 支持 | 不支持 | `[False]` | 布尔列表 | 限制自动 multi-buffer 只作用于 local buffer |
| `set_workspace_multibuffer` | 不支持 | 支持 | 不支持 | `[2, 4]` | `[2, 4]` | workspace multi-buffer 档位 |
| `enable_hivm_auto_cv_balance` | 不支持 | 支持 | 不支持 | `[True]` | 布尔列表 | 启用或禁用自动 CV balance |
| `tile_mix_vector_loop` | 不支持 | 支持 | 不支持 | `[2, 4]` | `[2, 4, 8]` | Vector loop 切分份数 |
| `tile_mix_cube_loop` | 不支持 | 支持 | 不支持 | `[2, 4]` | `[2, 4, 8]` | Cube loop 切分份数 |
| `enable_ubuf_saving` | 不支持 | 支持 | 支持 | `[True]` | 布尔列表 | 是否启用 ubuf 节省 |
三类算子对应的参数空间大小不同：`cube` 是纯矩阵乘法类算子，支持 `num_stages`、`unit_flag` 和
`limit_auto_multi_buffer_of_local_buffer`；`vector` 是纯向量算子，只有 `num_stages` 与
`enable_ubuf_saving`；`mix` 是混合 cube+vector 算子（默认类型），参数最全。

## 失效边界

参数名、默认值与支持矩阵随 Triton-Ascend 版本变化；本表抄录自固定 commit 的官方使用指南
（`ae07d3d1`），跨版本使用前重新核对。
