---
type: Guide
title: MoE 路由元数据约束（布局恒等式、三段构建、wave tasks、哨兵）
description: 设备侧路由元数据的强制约束：规范发送序与逆映射恒等式、统计→前缀和→散列三段构建、重复专家的稳定序号、wave tasks 五元组与哨兵、dropped 的 -1 语义以及整数宽度选择。
tags: [task.implementation, topic.mixture_of_experts, topic.data_movement, topic.implementation.synchronization]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_forward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/routing_layout.py
  role: implementation
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE 路由元数据约束（布局恒等式、三段构建、wave tasks、哨兵）

> 适用：任何在设备侧或 host 侧构建 MoE 发送/接收元数据的实现。
> 与 [moe_grouped_gemm_constraints.md](moe_grouped_gemm_constraints.md) 的 tile 表分工：
> 本卡管 route/桶/wave，tile 表管 GEMM 行分组。

## Layer 1：必须遵守（违反即不通过）

### L1.1 规范发送序与恒等式

以 `send_route_indices`（或等价的桶内发送序）作为全链共享序，并保持：

- `send_route_indices` 唯一且按专家分桶连续；桶内按路由出现序稳定排列。
- `send_token_indices == send_route_indices // topk`；若 token 以 `(token, k)` 展平，则 div 的除数必须是 `topk`。
- `route_to_send` 与 `send_route_indices` 是**互逆映射**，两者下标口径不同，不要混用：
  - `route_to_send[r] = k`：**原始 route 编号** `r` → **发送槽号** `k`；`r` 遍历 `num_routes`，dropped 位置为 `-1`。
  - `send_route_indices[k] = r`：**发送槽号** `k` → 原始 route 编号 `r`；长度等于有效 route 数，**不能用原始 route 编号去索引**。
  - 恒等式：对每个有效 route `r`，`send_route_indices[route_to_send[r]] == r`；dropped 的 route 满足 `route_to_send[r] == -1`。
- 最终的反向归约按 `send_route_indices` 遍历，不按接收序或 expert 序；接收序只在 dispatch 内部使用。

### L1.2 逆映射每次重置

- 每次调用前把 `route_to_send[:num_routes]` 整体填 `-1`；只对有效 route 写映射。
- 被丢弃（dropped）的 route 在 `route_to_send` 中保持 `-1`；散列阶段用 `valid` 掩码跳过，不得给丢弃 route 分配槽。
- 全丢弃时 `route_to_send` 必须全为 `-1`，不得残留上一轮的旧值。
- 输入侧 dropped 用“专家 id = num_experts”编码；kernel 内越界读取统一用 `other=-1`，两种哨兵不要混用。

### L1.3 三段式构建：统计 → 前缀和 → 散列

1. **统计**：每核先建私有 `int32` 直方图；非法/丢弃 route 不计入任何专家 bin。若用 0 填充桶，必须从 bin 0 扣回 `invalid_count`，避免填充被算成真实路由。
2. **前缀和**：用 exclusive cumsum 得到每 rank 的发送桶起点、每专家的接收起点、每专家的首 tile。`send_starts = running + cumsum(counts) - counts`，不要用 inclusive 后错一位。
3. **散列**：按 `(expert, 出现序号)` 写入 `send_token_indices`、`send_route_indices`、`route_to_send`；写指针来自上一步的游标，写后自增。

- 三步之间必须有 barrier/信号，确保所有核的直方图与游标已汇总；统计阶段未完成就读前缀和会得到局部计数。
- 大专家数（超过单次比较可容纳的宽度）与小专家数可以走不同散列分支，但两条分支必须产出**同一布局**；分支选择只影响性能，不影响结果。

### L1.4 重复路由的稳定序号

- 同一 token 的同一专家出现多次时，每个出现占一行；用“同专家且出现在我之前的有效 route 数”作为序号：
  `ordinal = Σ_j (expert_j == expert_i ∧ j < i ∧ valid_j)`。
- 行号 = 该专家游标 + `ordinal`；不同出现得到不同行，不得合并。
- 同专家成对比较的复杂度是 `rows × rows`；行数上界大时改用桶扫描 + 块内序号，但序号语义必须与上式一致。
- 参考实现的测试数据侧可能禁止同一 token 重复专家；kernel 侧仍要支持重复，两层约束不要互相替代。

### L1.5 接收表与哨兵

- `recv_expert_offs[EPR]` 存**总接收行数**作为末哨兵；每次调用重新写入，不能沿用上一轮。
- 每源专家/每 rank 的分段表按 `[EPR, W+1]` 布局，最后一列写 `sum(counts)` 作为末端；空段写 `start == end`。
- `recv_counts_by_source_expert` 的维度是 `[W, EPR]`（source-major）；`all_gather` 后按 `[peer, local_expert]` 索引，不要转置错位。
- 统计桶若额外保留“全部 route 数”哨兵桶（索引 `NUM_EXPERTS`），该桶只用于容量/前缀和闭环，不参与专家 GEMM；在代码里用注释标明。

### L1.6 wave tasks 五元组

- 每个 task 固定 5 个 `int32`：`(expert, row_base, begin, end, first_block)`；`begin/end` 是该 wave 窗口与专家行区间的交集，`row_base` 是专家行起点，`first_block` 是该专家首 block。
- 每 wave 的 task 数不要逐 wave 存数组，改用 `wave_task_offsets[MAX_WAVES+1]`；第 `w` 个 wave 的首 task 号写入 offsets，末尾把空 wave 到 `MAX_WAVES` 全部写成总 task 数，使空 wave 的 `[start,end)` 为空。
- `MAX_WAVES` 由容量推导：`ceil((max_recv + group_rows - 1 + EPR*(BM-1)) / group_rows)`；`max_tasks = MAX_WAVES + EPR`，不要在运行期扩容。
- task 按 wave 优先、wave 内专家优先排列；task 数只统计非空专家，空专家不产生 task。
- dispatch、FC1、FC2、回传共用同一张 wave 表，不在各阶段重新扫描路由。

### L1.7 整数宽度

- 计数、游标、偏移、tile 号、wave task 全用 `int32`；`route_to_send` 前向映射也用 `int32`。
- 只有 host 侧可能超过 `int32` 的展平索引、逆向排列才用 `int64`；不要把 `int64` 表传进 device 侧做逐元素比较。
- 表长度与容量上界用 host 常量传入，不在 device 侧 `tl.arange` 里写死魔数。

## 自检清单

- [ ] `send_token_indices == send_route_indices // topk`；`send_route_indices[route_to_send[r]] == r` 对每个有效 route 成立（用原始 route 编号 `r` 索引 `route_to_send`，不要反过来）。
- [ ] 每次调用重置 `route_to_send` 为 `-1`；全丢弃场景全 `-1`。
- [ ] 统计/前缀和/散列三段分离，段间有同步；填充桶的 invalid 已扣回。
- [ ] 重复专家按出现序号占不同行。
- [ ] `recv_expert_offs[EPR]` 与分段表末列哨兵每轮刷新。
- [ ] wave task 五元组、offsets 哨兵、空 wave 语义一致；表容量由容量公式推导。
- [ ] 元数据表用 `int32`；只有 host 展平索引用 `int64`。
