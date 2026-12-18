---
type: Guide
title: MoE 反向梯度约束（精度链、确定性归约、routing 梯度）
description: MoE 整步反向的强制约束：每个梯度的 producer→transport→accumulator→output dtype 链、partial 与最终累加用 FP32、routing 梯度 FP32 无损输出与 BF16 位拆分、按 descriptor 序的确定性归约、dropless 与单次飞行缓冲前提。
tags: [task.implementation, topic.mixture_of_experts, topic.precision, topic.parallelism]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/function/ascend/mega_moe/ops/backward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_backward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/replica_grad_reduce.py
  role: implementation
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE 反向梯度约束（精度链、确定性归约、routing 梯度）

> 适用：M3 整步任务，或任何输出权重/路由/hidden 梯度的 MoE 实现。
> 同时必须满足 [moe_fused_constraints.md](moe_fused_constraints.md) 与 [moe_launch_contract.md](moe_launch_contract.md)。

## 一个「fused 且输出梯度」的完整示例

`_dist.json` 写 `delivery.mode=fused` 且任务输出含 `grad_hidden` 时，编排形态是 M2、约束按 M3 全量叠加，
必须同时读下面三张卡，不能只读 M2：

| 要读的卡 | 拿它判什么 |
|---|---|
| [moe_fused_constraints.md](moe_fused_constraints.md)（M2） | 每方向一次 launch、核内 set/wait 成对、L0C tile 预算 |
| 本卡（M3 梯度） | 每个梯度的 dtype 链、FP32 部分和、routing 梯度无损输出、确定性归约 |
| [moe_launch_contract.md](moe_launch_contract.md) | launch 三档取值、`test.launch.check="none"`（整步不开启运行时计数）、saved 快照键集合 |

对应的 `delivery` 写法是 `single_launch_required=false` + `max_kernel_launches=null`，并在
`_dist.json.test.launch` 显式写 `check: "none"`（整步任务不开启运行时 launch 计数；
前向、反向各一次由静态 AST 与 precheck 记录保证，`_dist.json` 按整份任务校验，
写 `true`+`2` 会被预检直接拒绝）。

## Layer 1：必须遵守（违反即不通过）

### L1.1 每个梯度画一条完整 dtype 链

对每个输出梯度（`grad_hidden`、`grad_routing`、`grad_gate_up`、`grad_down`，以及中间 `grad_swiglu`/`grad_fc1_output`）写出四段：

`producer dtype → transport/staging dtype → owner accumulator dtype → final output dtype`

- 四段缺一段就视为未定义；代码里用注释或表把链固定下来。
- 不同梯度的链可以不同，但必须在 sketch 中逐项列出，不能按“都用 bf16”一刀切。
- 最终 cast 只发生在最后一次 store；中间阶段不要来回 cast。

### L1.2 部分和与累加器用 FP32

- 跨 rank 拉取/归约的部分和（partial）与 owner 累加器用 `FP32`；只有最终结果 cast 到输出 dtype。
- 若 transport 走 UDMA pull，partial 槽默认 `FP32`；走 getmem/bf16 staging 时可降为 `BF16`，但累加仍转 `FP32` 后再加。
- 选择 `FP32` partial 时，配套的 pull 路径与 native 权重梯度布局必须同时可用；不满足就在 host 侧报错，不要静默降级。
- 累加器在 workspace 中按形状与 dtype 记账；同一块内存不得同时充当 bf16 staging 与 fp32 累加器。

### L1.3 routing 梯度保持 FP32

- `grad_routing` 输出为 `FP32`，形状 `[tokens, topk]`；测试必须断言 dtype，不能只看数值。
- 跨 token 传输时，FP32 值拆成两个 BF16 存储槽：低 16 位与高 16 位分别按位模式写入，读回后拼接再 `bitcast` 回 FP32；**这是位拆分，不是数值 cast**，不得发生舍入。
- top-k 归约按 `j = 0..topk-1` 固定顺序累加，先 FP32 累加再一次 cast；不要用无序并行归约。
- `grad_gate`（内部量）同样保持 FP32，打包进 combine 的两个 BF16 槽；不要把 `grad_gate` 与 `grad_routing` 混为同一路径。

### L1.4 归约顺序确定

- owner 端按 descriptor 列表序号逐个累加；descriptor 的构造顺序固定（按 home expert 分桶，桶内按 peer/slot 枚举序）。
- 单 owner 累加路径强制 `num_programs == 1`；多核流水可以并行搬运，但**同一输出元素的浮点加法次序必须唯一**。
- 不用无序原子加；需要原子时先证明加法可交换且误差可接受，否则改为固定序归约。
- 跨 peer 的 replica 列表用排序后的顺序（如 `sorted(replicas)`），不依赖字典/集合迭代序。

### L1.5 反向前提要在入口断言

- dropless 前提：`total_send == num_routes` 时才能走静态路由表；否则在 enrich/入口报错并提示提高容量因子，不得带着 dropped 继续反向。
- 接收缓冲单次飞行：若 `saved["recv_hidden_sorted"]` 与 `peer_mem` 同 `data_ptr`，说明 dispatch 后被覆盖，必须拒绝反向。
- top-k 形状、`selected_experts.numel`、send/recv 置换一致性在入口做 tripwire；不一致直接失败。
- 反向使用的 workspace 必须校验 stream id；跨 stream 借用时放弃复用并重分配。

### L1.6 saved 与 recompute 二选一

- 每条路径要么保存 `fc1_output`，要么开启 `fc1_recompute` 并在反向重算；不要两条路径同时生效。
- 选择 recompute 时，反向必须能重放前向的 FC1 计算，且输入/权重引用仍有效；选择 saved 时，saved dtype（bf16/fp16/fp8）与其 scale 必须齐全。
- FP8 saved 需要额外保存 scale 与 group size；scale 为 FP32，缺失即报错。
- 两条路径的精度链都要按 L1.1 写出；recompute 不豁免 FP32 累加。

### L1.7 梯度校验覆盖全输出

- 逐个比较所有梯度输出，不只看 loss 标量或单个 `grad_hidden`。
- 除数值阈值外，加硬性检查：所有梯度有限（`isfinite`）；参考不得全零。
- 零值检查必须按梯度分别定，不能一律要求全 0：全零 `dy` 时所有梯度为 0；全零路由权时只检查 hidden / x 侧梯度为 0，`grad_routing_weights` 应等于 `dy·E(x)`（`dL/dw = dy·E(x)` 与 `w` 无关，`w=0` 时它仍可能非零）；未使用专家时只检查该专家的权重梯度为 0。
- 布局类量（发送序、逆映射）按精确相等；数值类按任务阈值，不要求逐位相等。
- 多 replica 扇入、热点/空专家、重复路由、缓冲复用、不同 transport 至少各有一个用例覆盖梯度链。

## 自检清单

- [ ] 每个梯度有四段 dtype 链，最终 cast 只在最后一次 store。
- [ ] partial 与 owner 累加器为 FP32；workspace 记账区分 staging 与 accumulator。
- [ ] `grad_routing` 为 FP32，跨 token 用两个 BF16 槽位拆分，无舍入；测试断言 dtype。
- [ ] owner 累加按 descriptor 序，单 owner 路径 `num_programs==1`。
- [ ] dropless、单次飞行缓冲、top-k 形状在入口断言。
- [ ] saved/recompute 二选一，FP8 saved 带 FP32 scale。
- [ ] 全梯度比较 ＋ 有限性/零值/未使用专家检查。
