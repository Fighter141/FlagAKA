---
type: API
title: al.scope 与跨核同步组合（scope/auto-sync/lane/barrier）
description: 融合 kernel 中 al.scope 的 core_mode 与 disable_auto_sync 组合语义、与 sync_block_all/sub_vec_id 的配套用法，以及 libshmem_device.barrier_all_vec 的适用边界与混合 barrier 分层写法。
tags: [task.lookup, topic.implementation.synchronization, topic.programming_model.execution_unit.cube, topic.programming_model.execution_unit.vector]
status: stable
sources:
- resource: https://gitcode.com/Ascend/triton-ascend/blob/c22984baa55e1506eadd7c72955d9bf669b1c959/third_party/ascend/language/cann/extension/scope.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_forward.py
  role: evidence
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/docs_ascend/en/api/shmem_device.rst
  role: supporting
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2]
---

# al.scope 与跨核同步组合（scope/auto-sync/lane/barrier）

本卡只讲**组合语义**：`al.scope` 怎么选 `core_mode`、`disable_auto_sync` 何时必须打开、
它和 lane 划分、核内屏障、跨 PE barrier 的配合。单个原语的签名与语义见
[ascend_ext_sync](ascend_ext_sync.md)、[ascend_ext_sub_vec_ops](ascend_ext_sub_vec_ops.md)；
本卡不重复它们的参数表。

## al.scope 的两个关键参数

```python
with al.scope(core_mode="cube" | "vector", disable_auto_sync=True):
    ...
```

| 组合 | 语义 | 适用 |
|---|---|---|
| `core_mode="cube"` | 块内是 Cube 核上下文 | matmul / fixpipe / L0C→UB |
| `core_mode="vector"` | 块内是 Vector 核上下文 | 激活、归约、标量、发布 |
| `disable_auto_sync=True` | 关闭编译器自动插入的跨核同步 | 融合 kernel 的**所有** scope |
| 省略 `disable_auto_sync` | 保留自动同步 | 仅单核简单 kernel；融合路径不要用 |

- 融合 kernel 里每个 `al.scope` 都显式写 `disable_auto_sync=True`；漏写会让编译器插入
  额外同步，phase 图与信号槽就与实际执行不一致。
- `core_mode` 必须与块内实际执行单元匹配：在 cube scope 里调 `sub_vec_id()`、在 vector
  scope 里发起 `tl.dot` 都属未定义行为。

## 与 lane 划分的配合

- `sub_vec_id()` 只在 `core_mode="vector"` 的 scope 内有效；用它把 Vector 核内工作分到
  lane 0/1。
- 标量、计数、signal 发布放在 lane 0；纯搬运可放 lane 1；packed dispatch/reduce 需要
  两 lane 时，在 phase 图里标明“双 lane 参与”。
- 同一 scope 内一条 lane 只做一个写者；跨 scope 复用 lane 前，先确认上一阶段的消费者
  已 `consume_token`。

## 与核内屏障的配合

- `sync_block_set/wait` 是**点对点**事件，必须在 producer/consumer 之间成对出现；
  `sync_block_all(mode, event_id)` 是**核组内**屏障，所有参与者无条件执行。
- 只用 `sync_block_all` 而不用 set/wait，无法表达“某块数据已就绪”；只 set/wait 而不
  barrier，又无法表达“全核进入下一 phase”。融合 phase 切换通常两者都要。
- `event_id` 只有 16 个，按 phase 复用时必须在 phase 图里登记占用区间，避免两个并发
  链路抢同一 event。
- `sync_block_all("all", id)` 覆盖 cube 与 vector；`"all_cube"`/`"all_vector"` 只覆盖
  单侧。选错模式会造成对侧未参与而提前返回。

## 跨 PE barrier：`barrier_all_vec` 的边界

`libshmem_device.barrier_all_vec()` 是 ACLSHMEM 的**全 PE 向量化 barrier**，
语义等价 `barrier_all`，但只涉及 vector 核，且要求已初始化 ACLSHMEM 对称内存/PE 环境。

- 它不是 `al.*` 原语，不能与 `al.sync_block_all` 互换：前者跨 PE，后者跨本卡核组。
- 没有 ACLSHMEM 上下文（例如纯 HCCL 的 910B2C 路径）时不要调用；改用 host 侧
  `torch.distributed.barrier` 或任务提供的集合接口。
- 该原语不完成未决的远端内存操作；需要保证远端写可见时，先 `quiet()` 再 barrier。
- 调用点必须在 `core_mode="vector"` 且 `disable_auto_sync=True` 的 scope 内。

## 混合 barrier 的分层写法

当同一 phase 既要同步本卡 cube/vector，又要同步跨 PE 的 vector 侧时，按三层执行：

1. `al.sync_block_all("all", event_id)` —— 本卡 cube 与 vector 到达；
2. `libshmem_device.barrier_all_vec()` —— 全 PE 的 vector 侧到达；
3. `al.sync_block_all("all", event_id)` —— 回到本卡，确保对侧 barrier 完成后才继续。

- 三次调用都必须由所有参与者无条件执行；任何一次放进条件分支都会挂死。
- 第 3 步不能省；只做第 1、2 步时，cube 侧可能在 peer 尚未到达前继续读数据。
- 该写法来自融合前向的混合阶段；HCCL 路径没有 `barrier_all_vec` 时，用 host 集合屏障
  替代第 2 步，并接受多一次 host 同步的代价。

## 常见错误

| 现象 | 根因 | 修法 |
|---|---|---|
| phase 间偶发读到旧数据 | 只 `sync_block_set` 未 `wait`，或 wait 的 event_id 与 set 不一致 | 成对检查 event_id 与 sender/receiver |
| 融合 kernel 挂死 | barrier 在 `if pid < n` 内 | barrier 移到所有 program 都执行的位置 |
| 自动同步与手写同步叠加 | scope 漏写 `disable_auto_sync=True` | 所有 scope 显式关闭 |
| 跨 PE barrier 无效果 | 无 ACLSHMEM 上下文却调 `barrier_all_vec` | 换 host 集合屏障或改用可用的 PE 同步 |
| lane 0 写的元数据被 lane 1 覆盖 | 两 lane 都进了发布分支 | 发布分支加 `sub_vec_id()==0` |
