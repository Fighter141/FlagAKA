---
type: Guide
title: MoE 融合单 kernel 约束（M2）
description: 前向融合单 kernel 形态的强制约束：每方向一次 launch、核内显式同步、lane 0 发布、fence+signal+token 可见性链、phase 串行、L0C tile 预算、launch options 与编译稳定性。
tags: [task.implementation, topic.mixture_of_experts, topic.implementation.synchronization, topic.parallelism]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_forward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/forward.py
  role: implementation
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE 融合单 kernel 约束（M2）

> 适用：`category: moe_fused`，或 `_dist.json.delivery.mode = fused`。
> 同时必须满足 [moe_routing_metadata_constraints.md](moe_routing_metadata_constraints.md) 与
> [moe_grouped_gemm_constraints.md](moe_grouped_gemm_constraints.md)；整步任务再加
> [moe_gradient_constraints.md](moe_gradient_constraints.md) 与 [moe_launch_contract.md](moe_launch_contract.md)。

## Layer 1：必须遵守（违反即不通过）

### L1.1 每方向一个 kernel，host 只做规划

- 前向只允许 **1 次 device launch**；host 侧只做拓扑/容量/缓冲规划、签名装配和一次 launch。
- 反向整步同样按方向计一次；**不得按 expert、按 wave 或按 phase 再起 kernel**。
- 规划阶段可以多次 host 调用（计数交换、偏移构造），但一旦进入 kernel，路由后的 dispatch、GEMM、激活、combine 全部在本次 launch 内完成。
- 若实现需要辅助 launch（预取、清零），必须计入交付契约的 launch 数并显式声明；不能“藏”在工具函数里。

### L1.2 核内同步必须显式

- 进入任何 `al.scope(core_mode=...)` 时置 `disable_auto_sync=True`；需要自动注入的边界也置 `disable_auto_inject_block_sync=True`。
- 每个跨核生产者/消费者对必须**成对**出现 `sync_block_set` 与 `sync_block_wait`；不得只 set 不 wait，也不得依赖隐式 barrier。
- grid 级 barrier 必须由**所有 program 无条件执行**；把 barrier 放进 `if pid < n` 分支会挂死。
- 纯 vector 阶段之间用 `sync_block_all` ＋ `barrier_all_vec` 分层；不要用一个 barrier 同时承担核内与核间语义。
- 同步点数量固定、与数据相关的分支不得改变是否执行 barrier。

### L1.3 lane 分工固定

- 标量、计数、发布、信号类操作只在 `sub_vec_id()==0` 的 lane 执行；其他 lane 不重复写同一地址。
- 纯搬运/分发类操作可放到独立 lane（例如 `sub_vec_id()==1`）；packed dispatch 与 reduce 需要两个 lane 都参与时，在 sketch 的 phase 图里标明。
- 同一 phase 内一条 lane 只能有一个写者；跨 phase 复用 lane 前先确认上一 phase 的写已 consume。

### L1.4 跨 rank 可见性走完整链

按固定次序执行，缺一步都视为错误：

1. 本地写 payload；
2. `local_fence`（保证写对本核可见、按序发出）；
3. 发布 signal（写 peer 可见的 signal 槽，带 epoch）；
4. 对端 `wait`（等待值包含 epoch，不能只等 0/1）；
5. `consume_token`（确认槽已被本端消费，允许生产者复用）；
6. 再 `local_fence` 允许下一轮覆盖。

- 禁止裸读 peer 内存、裸写 signal，或只 wait 不 consume。
- 信号槽数量与等待范围由容量推导；等待区间取 route 实际范围与 source 区间交集，不要全表扫描等待。
- 910B2C+HCCL 下若没有设备侧直拉/UDMA，只能使用可用的 store-signal 与 barrier；不得把 950/UDMA 专有协议写进通用模板。

### L1.5 phase 串行与阶段图

- 生成前先给出 phase 图：节点 = phase，边 = 依赖，标注 `vector`/`cube`/混合与所用信号槽。
- 同一 phase 内的独立 row/tile 可并行；跨 phase 必须按图的拓扑序执行，共享 slot 的 phase 之间插入显式 wait。
- 前向的典型串行骨架固定为：统计/计数 → 前缀和与桶构造 → dispatch → FC1 → 激活 → FC2 → combine/回传；每次按任务推导具体节点数，不要照抄固定 16 段。
- 后向的 phase 依赖图（P1/P2∥P3/P4/P5 一类）必须每次推导；不得默认某两个 phase 可以并行。
- 阶段图里标注每个 slot 的生产者与末消费者；slot 释放只能发生在末消费者之后。

### L1.6 tile 与 L0C 预算

- 每个 GEMM tile 的 `BM*BN` 必须不超过目标架构的 L0C accumulator 元素预算；超预算时先减 `BN`（保持 `BN≥16`）或减 `BM`，不要硬开大 tile。
- 所有 tile 维度取 **2 的幂且 ≥16**；非 2 的幂 tile 在 host 侧拒绝。
- FC1 的 `BM` 必须与 combine 的 `BM` 一致；否则跨 phase 的行映射断裂。
- group/wave 窗口取 2 的幂且在 `[1, 64]`；窗口数与核数、`ceil(rows/BM)` 一起推导。
- `BM*BN` 超过 `128*256` 的配置必须同时置 `no-l0c` 多 buffer 限制；否则 L0C 溢出。

### L1.7 launch options 与缓冲策略

- 前向默认：`enable_mixed_cv=True`、`disable_auto_inject_block_sync=True`、`limit_auto_multi_buffer_buffer="only-cube"`、`set_workspace_multibuffer=0`。
- Cube 与 Vector 的 buffer 预算**分开核算**；`only-cube` 只约束 cube 侧多 buffer，不代表 vector 侧可超 UB。
- UB 预算要计入双缓冲、stage 数与临时张量；先减少同时驻留的 tile 数，再谈增大 tile。
- 大 tile 分支与普通分支的 launch options 必须由同一预算函数决定，不要在两处各写一份阈值。

### L1.8 编译稳定性

- 运行期会变化的量（路由派生整数、实际行数、tile 数、wave 数）一律放入 `do_not_specialize`；只把几何常量（`BM/BN/BK`、专家数上界、topk）作为 `constexpr`。
- `do_not_specialize` 列表必须覆盖所有随 batch/路由变化的标量参数；漏一个就会在 shape 变化时重编译。
- 可选绑定（UDMA 适配器一类）在 JIT 外解析，缺失时传 `None`；不要把可选依赖做成编译期分支。
- 索引用 `//` 而不是 `%` 求商；避免在 device 侧做字符串/动态结构。
- 用全新 cache 复现一次编译，确认 phase 裁剪与 constexpr 组合没有产生额外 specialization。

## 自检清单

- [ ] 前向/反向各 1 次 device launch，host 未在 expert/wave 循环里起 kernel。
- [ ] 所有 scope 关闭 auto sync；set/wait 成对；grid barrier 无条件执行。
- [ ] 标量/发布只在 lane 0；每 phase 每 lane 单写者。
- [ ] payload 写 → fence → signal(epoch) → wait → consume → fence 链完整。
- [ ] phase 图存在，slot 生产者/末消费者已标注。
- [ ] `BM*BN` 在 L0C 预算内，tile 为 2 的幂且 ≥16，FC1 与 combine 的 `BM` 相同。
- [ ] 大 tile 分支带 `no-l0c`，cube/vector 预算分算。
- [ ] 所有运行期变化标量在 `do_not_specialize`，全新 cache 复现通过。
