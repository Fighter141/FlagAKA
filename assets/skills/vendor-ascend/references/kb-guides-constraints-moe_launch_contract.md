---
type: Guide
title: MoE 交付 launch 契约与 saved 快照约束
description: 融合/分布式 MoE 任务的 launch 数契约（1/2/null 三档）、契约来源优先级、静态 AST 与运行时 profiler 双门禁、saved 快照的键集合/身份/生命周期以及禁止静默回退。
tags: [task.implementation, topic.mixture_of_experts, topic.implementation.synchronization, topic.implementation.kernel_launch]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/function.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/forward.py
  role: implementation
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE 交付 launch 契约与 saved 快照约束

> 适用：`_dist.json.delivery` 存在的任务，以及声明 `fused_single_kernel` / `host_orchestrated` 的任务。
> launch 数的实现约束见 [moe_fused_constraints.md](moe_fused_constraints.md)；
> 本卡管“契约怎么声明、怎么被检查、快照怎么保活”。

## Layer 1：必须遵守（违反即不通过）

### L1.1 三档取值

| 任务形态 | `single_launch_required` | `max_kernel_launches` | `delivery.mode` |
|---|---|---|---|
| 仅前向融合 | `true` | `1` | `fused` |
| 前向 + 反向整步 | `false` | `null` | `fused` |
| host 编排多 kernel | `false` | `null` | `host_orchestrated` / `multi_kernel` |

- `max_kernel_launches` 只允许正整数或 `null`；`null` 表示不约束，不是“0”。
- `single_launch_required=true` 时校验器要求 `max_kernel_launches=1`，因此“整步要两次 launch”
  不能靠 `true`+`2` 表达：`_dist.json` 是按**整份任务**校验的，方向粒度表达不了。
- 反向整步按方向各一次（前向一次、反向一次），契约里写 `single_launch_required=false`、
  `max_kernel_launches=null`，在 precheck 记录“按方向计数”的说明；不要写 `true`+`2`，会被预检拒绝。
- `_dist.json.test.launch` 的字段名是 `max_kernel_launches`（写成 `test.launch.max` 会被判“未知字段”）；
  两份文件冲突时任务文件优先，并在 precheck 记录。
- **整步（前向 + 反向）与 host 编排两档不开启运行时 launch 计数**：`_dist.json.test.launch` 必须显式写
  `check: "none"`。原因是 `check` 缺省时默认就是 `"runtime"`，而运行时计数要求
  `max_kernel_launches` 有正整数上限（`fused_bench.py` 在 `allowed_launches is None` 时报
  “未声明 test.launch.max_kernel_launches”并退出 2）；这两档按上表 `max_kernel_launches` 为 `null`，
  照缺省开检查必然报错，所以必须显式关闭，不能依赖缺省。
- 运行时 launch 计数的验收口径**只覆盖前向融合档**（`single_launch_required=true`、
  `max_kernel_launches=1`：静态 AST 数 host 侧 launch 调用点 + 运行时 profiler 计数双门禁）。
  整步任务的“前向一次、反向一次”由静态 AST 与 precheck 阶段 `single_launch_required=false` 的记录保证，
  不由运行时计数保证。
- 不要用 `max_kernel_launches=2` 表达“前向一次、反向一次”：该上限约束的是**总次数**，识别不出
  “两次都是前向”的情况；且 `single_launch_required=true` 时校验器强制要求上限为 1，写 2 会被预检拒绝。

### L1.2 契约来源优先级

按下列顺序读取，命中即停：

1. 任务旁 `{op}_dist.json` 的 `delivery`；
2. 显式 CLI 参数（`--max-kernel-launches` 一类）；
3. 项目 `triton_op_generator.config.json`；
4. `precheck.json.delivery_contract`；
5. 默认 `single_launch_required=true`、`max_kernel_launches=1`。

- `precheck.json` 必须记录**生效值**与 `delivery_contract_source`（`task`/`cli`/`config`/`default`）。
- 任务覆盖 config 时允许两者不一致，但必须记录来源；仍按生效值做违规判定。
- 未声明 `delivery` 的 `_dist.json` 不得被当成 `host_orchestrated` 的默认；门禁必须继续往下读
  CLI / config / precheck，并把 `delivery_contract_source` 标成实际命中的那一级（不能标 `task`）。

### L1.3 静态与运行时双门禁

- **静态**：AST 统计 host 侧 device launch 调用点（kernel launch、`launch_*` 包装），与 `max_kernel_launches` 比较；包装函数要能穿透一层，不能因为套了 helper 就漏计。
- **运行时**：用 profiler 的 `kernel_details.csv` 统计实际 kernel 行数；只统计实现模块声明的 `DIST_KERNEL_NAMES` 中的名字，名字不匹配按失败处理（退出码 2）。
- 静态与运行时任一超限即失败；两者都通过才写 `verify_result.json`。
- 辅助 launch（预取、清零、barrier kernel）必须计入运行时行数，并显式出现在 `DIST_KERNEL_NAMES` 中；不得用未声明的名字规避统计。
- `DIST_KERNEL_NAMES` 是**生成器侧契约**；参考实现不一定提供该符号，生成任务必须自己声明。

### L1.4 saved 快照的最小键集合

- 前向结束必须保存：`fc1_output`（或 recompute 标记）、`recv_weights_sorted`、`hidden_states`、`selected_experts`、`routing_weights`、`recv_expert_offsets`、`recv_counts_by_source_expert`、`send_token_indices`、`send_route_indices`、规划标量包。
- 输入张量可零拷贝引用，但必须在异步 kernel 期间保活（keepalive）；元数据表（int32）要 clone，避免被下一轮覆盖。
- 反向入口校验必需键齐全；缺键报“missing …”并指明键名，不要用空张量兜底。
- recompute 路径可省略 `fc1_output`，但必须保留重算所需的输入引用与权重引用。

### L1.5 快照身份与失效

- 身份由三件事组成：owner token（算子实例标识）、`routing_generation`（每次 forward 自增）、张量对象身份（同一 tensor 只存一份）。
- 反向前校验 owner token；不匹配报“belongs to another operator instance”。
- `routing_generation` 不匹配时，只有显式标记为单 kernel 快照才允许继续；否则拒绝。
- 同一算子的新 forward 会使旧 saved 失效；支持交错前后向时，必须保证每个 saved 树独立、互不覆盖。
- 规划标量包用完后显式释放回池；缺失或已释放时报错，不重新构造。

### L1.6 单 stream 与缓冲复用

- 前向、反向使用同一 stream；workspace 借用时校验 stream id，跨 stream 不复用。
- 接收缓冲是单次飞行；反向若发现它已被 dispatch 覆盖，必须拒绝。
- saved 的 workspace 优先复用前向的；形状或 dtype 不匹配时重分配，不原地强转。

### L1.7 禁止静默回退

- 融合路径失败时不得自动切到 host 编排并仍按 `max_kernel_launches=1` 报告；必须显式失败或显式改写契约并记录来源。
- 缺少 UDMA/shmem 等可选依赖时，允许降级到 HCCL 路径，但要在 precheck 记录 `transport_fallback` 与原因。
- 运行时 launch 超限不得通过“合并统计”或过滤 kernel 名来“修复”；只能改实现或改契约。

## 自检清单

- [ ] `_dist.json.delivery` 与三档表一致，`max_kernel_launches` 为 1/2/null。
- [ ] 整步与 host 编排档已显式写 `test.launch.check="none"`（缺省会按 `runtime` 开检查并报错）。
- [ ] precheck 记录生效值与 `delivery_contract_source`。
- [ ] AST 统计穿透一层 wrapper；运行时只统计 `DIST_KERNEL_NAMES`。
- [ ] 辅助 launch 已声明并计入。
- [ ] saved 键集合完整；元数据 clone、输入 keepalive。
- [ ] owner token 与 `routing_generation` 校验；单 kernel 快照标记正确。
- [ ] 同 stream、单次飞行缓冲、workspace stream 校验。
- [ ] 无静默回退；降级有记录。
