---
type: Guide
title: MoE 分布式/融合算子写法分类（定 category 的路由索引）
description: MoE、EP、MC2 与带 `_dist.json` 任务的唯一分类入口：按「通信与计算由谁编排、kernel 如何组织」分为 host 编排、融合单 kernel、整步反向三类，给出判别顺序、叠加约束卡与生成形态要求。
tags: [task.design, topic.mixture_of_experts, topic.parallelism, topic.data_movement.communication.collective_communication]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/forward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/backward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_forward.py
  role: implementation
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE 分布式/融合算子写法分类（定 category 的路由索引）

> 本卡是 MoE / EP / MC2 与带 `_dist.json` 任务定 `category` 的唯一入口。
> 先按本卡确定写法类，再去读对应约束卡并逐条摘录其 Layer 1。
> 不要先按 attention 家族或「非注意力」类别强行归类。

## 分类口径：看通信与计算的编排边界

判据同样是**打开实现看骨架**：通信由 host 上的集合调用编排，还是由设备侧 kernel 内的信号/搬运完成；
整个前向/反向是一个 launch 还是多个 launch。写法相同的任务共用同一套约束与模板。

| 写法类 | 骨架特征 | `category` | 主约束卡 |
|---|---|---|---|
| **L0 单 rank 计算子图** | 单卡任务，无进程组、无跨 rank 通信；主链是 grouped GEMM / 激活 / 归约 | 按主算子语义归类（如 `matrix_compute`） | [moe_grouped_gemm_constraints.md](moe_grouped_gemm_constraints.md) |
| **M1 host 编排** | `forward` 内初始化进程组，host 侧执行集合通信（`all_gather`/`all_to_all_single`/`all_reduce`/`barrier`），本地计算按 expert 循环启动 kernel | **`moe_dist`** | [moe_dist_constraints.md](moe_dist_constraints.md) ＋ [moe_grouped_gemm_constraints.md](moe_grouped_gemm_constraints.md) ＋ [moe_routing_metadata_constraints.md](moe_routing_metadata_constraints.md) |
| **M2 融合单 kernel** | host 只做规划与**每方向一次 launch**；路由元数据、dispatch、GEMM、激活、combine 全在设备侧，用显式同步/信号槽串 phase | **`moe_fused`** | [moe_fused_constraints.md](moe_fused_constraints.md) ＋ [moe_routing_metadata_constraints.md](moe_routing_metadata_constraints.md) ＋ [moe_grouped_gemm_constraints.md](moe_grouped_gemm_constraints.md) |
| **M3 整步（前向＋反向）** | 输出为梯度（`grad_hidden`/`grad_routing`/`grad_gate_up`/`grad_down`），前向一次、反向一次 launch；saved 或 recompute 固定一种 | **`moe_fused`** | M2 全部 ＋ [moe_gradient_constraints.md](moe_gradient_constraints.md) ＋ [moe_launch_contract.md](moe_launch_contract.md) |

## 判别顺序（从上到下，命中即停）

1. **先看输出是否含梯度**：任务输出为梯度或多输出含梯度 → 直接进 M3；后面的 mode 判断只定“编排形态”，不得止步于 M2。
   M2 那半张卡不含梯度与 launch 契约，读卡流程停在“先看交付契约”就会漏读 M3 必须叠加的两张卡。
2. **再看交付契约**：任务旁 `_dist.json` 存在时读 `delivery.mode`；`host_orchestrated` → M1，`fused` → M2，
   `multi_kernel` → 按 M1 编排但 launch 数不约束。`fused` 且输出含梯度时，编排按 M2、约束按 M3 全量叠加。
3. **看 launch 与同步**：host 侧存在每 expert 一次的 kernel 启动 → M1；host 仅一次 launch 且 kernel 内有 `sync_block_all`/信号槽 → M2。
4. **看通信位置**：`torch.distributed` 集合调用出现在 `forward`/`backward` 的 host 代码 → 至少 M1；集合通信只出现在 kernel 内的设备函数 → M2。
5. **都没有**：单卡任务按主算子语义归类，但 MoE 相关部分仍读 grouped GEMM 与 routing 元数据卡。

## 叠加与优先级

- **任务契约优先**：`_dist.json.delivery` 高于项目 `triton_op_generator.config.json`；冲突以任务为准，并在 `precheck.json` 记录 `delivery_contract_source=task`。
- **未声明 `delivery` 不算契约**：`_dist.json` 只写了 `world_size` 时，门禁不得默认成 `host_orchestrated`，
  必须继续按 CLI → config → precheck 取值，`delivery_contract_source` 记实际命中的那一级。
- **M3 叠加 M2**：整步任务必须同时满足融合 kernel 与梯度精度约束；不得只读其中一份。
- **M1 叠加 grouped GEMM 与 routing 卡**：host 编排不豁免 tile 预算与路由表恒等式。
- **L0 也读 grouped GEMM 卡**：单 rank 子图不读 `moe_dist`/`moe_fused` 的网络条款，但必须读 tile 与路由布局条款。

## 新增子类的规矩

- 出现新的「通信由谁编排」形态（例如新的设备侧传输原语、跨 stream 编排）时，先判断能否并入 M1/M2/M3；不能并入才新增写法类。
- 新增写法类必须在同一变更中新建对应约束卡、更新本卡判别表与 [index.md](index.md)，并给出至少一个可复核实现来源。
- 本卡只定类别与卡路由，不复制各约束卡的 Layer 1。
