---
type: Guide
title: MoE 路由 pattern 与用例覆盖（local/cross/hot/duplicate/collapsed/churn）
description: 生成 MoE/EP 任务时应覆盖的路由分布与其验证期望：本地命中、跨 rank、均衡、热点、重复、坍缩与逐轮抖动，给出触发条件、构造方式与必须检查的布局/容量/梯度项。
tags: [task.testing, topic.mixture_of_experts, topic.parallelism]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/test/ascend/mega_moe_full/test_moe_suite.py
  role: evidence
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/test/ascend/mega_moe_full/test_backward_smoke.py
  role: evidence
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE 路由 pattern 与用例覆盖（local/cross/hot/duplicate/collapsed/churn）

> 适用：为 MoE/EP 任务设计精度用例与 smoke 用例。
> 约束条款见 [moe_dist_constraints.md](moe_dist_constraints.md)、
> [moe_routing_metadata_constraints.md](moe_routing_metadata_constraints.md)、
> [moe_gradient_constraints.md](moe_gradient_constraints.md)。

## 覆盖面要求

一个可交付的 MoE 任务至少覆盖下表中的 **local、cross、hot、collapsed、duplicate** 五类；
有反向时再加 **churn**。每类至少一例，且用例名能直接看出 pattern。

| pattern | 触发条件 | 构造方式 | 必须检查 |
|---|---|---|---|
| **local** | 所有 route 的专家都落在本 rank 的 EP 分区 | 把专家 id 限制在 `[ep_rank*EPR, (ep_rank+1)*EPR)` | 接收行数 = 本 rank 发送数；无跨 rank 流量；`route_to_send` 全有效 |
| **cross** | 每个 rank 都有 route 发往其他 rank | 专家 id 覆盖全 `[0, E)`，且每 rank 至少一个远端专家 | 对称计数一致；所有 rank 的接收表非空；跨 rank dispatch 顺序稳定 |
| **balanced** | 各专家接收行数接近 `tokens*topk/E` | 专家 id 均匀采样 | 各专家 tile 数差 ≤1；wave 数接近上界；无空专家 |
| **hot** | 少数专家接收绝大多数行 | 把大部分 route 指向 1–2 个专家 | 热点专家 tile 数 = `ceil(rows/BM)`；其余专家仍正确占位；不越容量 |
| **duplicate** | 同一 token 对同一专家出现多次 | 同一 token 的 top-k 里重复填同一专家 id | 每个出现占独立发送行；`route_to_send` 逆映射精确；接收侧行数不合并 |
| **collapsed** | 全部 route 被丢弃或只落一个专家 | 专家 id 全填 `num_experts`（dropped）或全填 0 | 全丢弃时 `route_to_send` 全 `-1`；接收行数为 0；梯度为零或整块命中，不崩 |
| **churn** | 相邻两轮的路由分布显著不同 | 两轮用不同随机种子/不同热点专家 | 第二轮不残留第一轮的游标/逆映射；saved 与 tile 表按 generation 重建 |

## 容量边界用例

除 pattern 外，至少补三类边界：

- **容量贴边**：接收行数正好等于 `ceil(tokens*topk*capacity_factor)`；验证不越界、不静默截断。
- **容量溢出**：构造超过上界的接收行数；期望 host 侧**报错并打印实际/上限**，而不是产生错误结果。
- **空 rank**：某个 rank 本轮没有任何 route；它仍须参与所有集合调用并正常退出。

## 形状与开关组合

- 专家数分两档：`E <= 单次比较宽度` 与 `E > 单次比较宽度`，确保散列的快慢两条分支都跑到。
- 每 rank 专家数 `EPR` 取 1 与非 1 各一例；`world_size` 至少覆盖 2 与 4。
- 有反向时，saved 与 recompute 各跑一次；FP8 saved 若启用，单独加 scale 用例。
- 反向用例要同时含“全零 dy”“全零路由权”“未使用专家”三种退化输入；三者**检查的梯度范围不同，不可统一要求全梯度为 0**：
  - 全零 `dy`：所有梯度应为 0；
  - 全零路由权：hidden / x 侧梯度（如 `grad_hidden`）为 0，但 `grad_routing_weights` 应等于 `dy·E(x)`（`y = w·E(x)` 时 `dL/dw = dy·E(x)`，与 `w` 无关），**不要纳入零值检查**；
  - 未使用专家：仅该专家的**权重梯度**为 0。

## 判定口径

- 布局类（专家 id、发送序、逆映射、接收偏移）按**精确相等**。
- 数值类按任务阈值，逐 rank 比较后 `all_reduce(MIN)` 汇总；任 rank 失败即整体失败。
- 梯度类除阈值外，必须检查有限性、零值精确性、未使用专家为零、参考非全零。
- 不允许“部分匹配即通过”；失败用例要保留首个失败 rank 与用例号。

## 自检清单

- [ ] local/cross/hot/collapsed/duplicate 各有至少一例；有反向加 churn。
- [ ] 容量贴边、容量溢出、空 rank 各一例。
- [ ] 专家数覆盖散列两条分支；`EPR` 与 `world_size` 覆盖非平凡组合。
- [ ] 反向覆盖 saved/recompute，退化输入产生精确零。
- [ ] 布局精确、数值逐 rank、全梯度检查。
