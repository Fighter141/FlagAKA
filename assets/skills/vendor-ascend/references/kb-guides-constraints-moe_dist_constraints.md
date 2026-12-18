---
type: Guide
title: MoE host 编排分布式算子约束（M1）
description: 通信由 host 集合调用编排、本地计算按 expert 起 kernel 的 MoE/EP 算子的强制约束：拓扑来源、对称计数重建、容量证明、缓冲区生命周期、通信计算边界、执行顺序与逐 rank 精度判据。
tags: [task.implementation, topic.mixture_of_experts, topic.parallelism, topic.data_movement.communication.collective_communication]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/forward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/reference/baselines.py
  role: supporting
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE host 编排分布式算子约束（M1）

> 适用：`category: moe_dist`，或 `_dist.json.delivery.mode = host_orchestrated` / `multi_kernel`。
> 同时必须满足 [moe_grouped_gemm_constraints.md](moe_grouped_gemm_constraints.md) 与
> [moe_routing_metadata_constraints.md](moe_routing_metadata_constraints.md)。
> 分类入口见 [moe_dist_writing_classification.md](moe_dist_writing_classification.md)。

## Layer 1：必须遵守（违反即不通过）

### L1.1 拓扑只有一个来源

- 进程组大小、EP 组大小、rank 映射、可用通信域**只从任务旁 `_dist.json` 读取**；没有该文件时按任务 `world_size` 显式声明，不得从 `torch.npu.device_count()` 或环境变量推断。
- 全局 rank = 节点偏移 + 本地 rank；设备号用本地 rank，不要用跨节点绝对 device id。
- 初始化 `init_process_group` 的 backend/超时与 `_dist.json.test.harness` 一致；`host` 形态才允许 host 侧集合调用。

### L1.2 对称计数必须先交换再建桶

- 接收侧计数不能从 `all_to_all_single` 的返回值里猜；先用 `all_gather`（或等价）交换每 rank 的发送计数矩阵，再构造接收计数、专家偏移与桶起点。
- **所有 rank 必须执行同一组集合调用，即使本 rank 路由为空**；按 rank 条件跳过集合调用会造成挂死。
- 计数矩阵维度写作 `[world, experts_per_rank]`，不要压成一维后再按 rank 隐式切分。

### L1.3 容量要有证明，溢出必须报错

- 显式写出 `max_received_rows = ceil(tokens × topk × capacity_factor)`，并在 host 断言实际接收行不超过该值。
- `capacity_factor` 对宽 world 要单独放大；溢出时**抛错并打印实际/上限**，不得静默截断或丢弃尾行。
- 反向链路若要求 dropless（发送总数 == 路由总数），在入口断言并在文档中写明；不满足时提示提高 `capacity_factor`，不要改写路由。

### L1.4 对称缓冲区一次分配、按几何复用

- 每个 rank 按**相同几何**分配对称缓冲区（`peer_mem`/`signal_mem` 一类），容量取所有 rank 上界的最大值；不要按本 rank 局部计数分配。
- 缓冲区按 refcount 获取/释放，只允许同 stream 复用；释放发生在反向结束之后，不在前向中途缩容。
- 记录每个缓冲区的 dtype 与元素计数；跨步复用时先校验形状与 dtype，不匹配就重分配，不要原地 `view` 成不同语义。

### L1.5 通信与计算的边界

- host 只做元数据簿记：计数交换、偏移/桶构造、容量断言、launch 规划；**路由后的 token 计算（dispatch 权重、GEMM、激活、combine）留在 kernel**。
- 禁止 host 侧 `topk`、`bmm`/`einsum`、`x.cpu()` 参与计算；`topk` 若在计时外，必须在任务里显式声明其位置。
- 单次前向的 host 同步点数量要可枚举；不要在 expert 循环里逐 expert 做集合通信。

### L1.6 执行顺序固定

按下列顺序执行，且每一步在所有 rank 上同构：

1. 交换发送计数 → 校验总量；
2. 构造接收偏移、发送桶起点、桶目标起点；
3. 构造 tile/block 计数与 wave 元数据；
4. 用 `all_reduce(MAX)` 对齐所有 rank 的上界（tile 数、wave 数、缓冲行数）；
5. 分配/复用对称缓冲；
6. 启动本地 compute kernel；
7. 反向按相反顺序释放与归约。

- 第 3 步的 tile 上界必须在第 4 步之后才用于 launch，避免 rank 间几何不一致。
- 所有 rank 的 launch 参数（grid、workspace 行数）必须相同。

### L1.7 逐 rank 精度判据

- 每个 rank 用自己的分片与**分布式 oracle**比较；不允许把多 rank 结果拼到 rank 0 再比。
- 全局门禁用 `all_reduce(MIN)` 汇总各 rank 的通过位；任一 rank 失败即整体失败，且保留首个失败 rank 的用例号。
- 输出按 rank 独立比较，不要求跨 rank 逐位相等；布局类输出（专家 id、dispatch 顺序）按精确相等，数值类按任务阈值。

### L1.8 路由映射恒等式与重置

- 保持 `send_token_indices == send_route_indices // topk`；`route_to_send` 是 `send_route_indices` 的精确逆映射。
- 每次调用前把 `route_to_send` 重置为 `-1`；只对有效 route 写映射，被丢弃的 route 保持 `-1`，不得散落到其他槽。
- 同一 token 的重复专家要各自占一行（稳定序号区分），不能合并成一行。

### L1.9 环境与失败处理

- 只使用 `_dist.json.env` 白名单中的环境变量；`MASTER_ADDR`/`MASTER_PORT`/socket 端口段由 harness 注入，实现里不要硬编码。
- 任一 rank 抛错后，其余 rank 必须能在下一个集合点退出；不要让失败 rank 之外的进程继续等待。
- 超时值从任务读取，不在代码里写死分钟数。

## 自检清单

- [ ] 拓扑、world、EP 组大小全部来自 `_dist.json` 或任务声明。
- [ ] 计数交换在构造桶之前，且所有 rank 无条件执行。
- [ ] 容量上界有公式、有断言、溢出报错。
- [ ] 对称缓冲一次分配、按 refcount/stream 复用。
- [ ] host 无路由后计算；expert 循环内无集合通信。
- [ ] 执行顺序 1→7 在所有 rank 同构，grid/workspace 参数一致。
- [ ] 逐 rank 比较 + `all_reduce(MIN)` 门禁。
- [ ] `route_to_send` 每次重置 `-1`，恒等式成立。
- [ ] 环境变量取自白名单，超时取自任务。
