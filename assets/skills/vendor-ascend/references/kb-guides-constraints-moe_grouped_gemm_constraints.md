---
type: Guide
title: MoE grouped GEMM 约束（tile 预算、专家映射、wgrad 分块）
description: MoE 中 FC1/FC2 与权重梯度的 grouped GEMM 强制约束：L0A/L0B/L0C 分账、expert→tile 映射、tile 表与路由表解耦、FC1 与 combine 的 BM 对齐、wgrad 分块与跨 rank 写所有权。
tags: [task.implementation, topic.mixture_of_experts, topic.implementation.memory_management, topic.implementation.synchronization]
status: stable
sources:
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_forward.py
  role: implementation
- resource: https://gitcode.com/Ascend/Triton-distributed-ascend/blob/3ce98845752651a1c5c69317c283254aca770de1/python/triton_dist/kernels/ascend/mega_moe/fused_backward.py
  role: implementation
created_at: '2026-12-04T00:00:00Z'
updated_at: '2026-12-04T00:00:00Z'
platforms: [a2, a3]
---

# MoE grouped GEMM 约束（tile 预算、专家映射、wgrad 分块）

> 适用：L0 单 rank 子图、M1 host 编排、M2 融合 kernel 中的 FC1/FC2 与权重梯度。
> 路由表本身的约束见 [moe_routing_metadata_constraints.md](moe_routing_metadata_constraints.md)；
> 融合 kernel 的 launch 约束见 [moe_fused_constraints.md](moe_fused_constraints.md)。

## Layer 1：必须遵守（违反即不通过）

### L1.1 三块片上存储分开核算

- 按 dtype 显式写出三笔预算：
  - L0A：`BM × BK × sizeof(dtype_a)`；
  - L0B：`BK × BN × sizeof(dtype_b)`；
  - L0C：`BM × BN × sizeof(accum_dtype)`。
- 三笔各自不超过目标架构对应容量；**不要只检查 L0C**，也不要用一个总字节数把三块混算。
- `BM × BN` 由 L0C 决定；`BM × BK` 与 `BK × BN` 由 L0A/L0B 决定。先定 `BN`，再反解 `BM` 与 `BK`，最后校验三者都合法。
- 910B/910C 与 950 的容量不同；卡片规则按符号预算执行，具体数字取目标架构规格，不从别的架构抄。

### L1.2 tile 落在 UB 与 L1 的双缓冲预算内

- UB 预算要计入多 buffer、stage 数与同时驻留的临时张量；`limit_auto_multi_buffer_buffer="only-cube"` 只约束 cube 侧，不代表 vector 侧有余量。
- 双缓冲时按 `2 × tile_bytes` 计；三 stage 按 `3 ×`。先减少 stage 数或同时驻留 tile 数，再考虑缩小 `BM/BN`。
- 放不下时优先减 `BN`（保持 `BN≥16`），因为 `BM` 往往被 combine 或 wgrad 的所有权约束锁死。
- 大 tile 配置在 host 侧触发 `no-l0c`；普通配置不要带该选项。

### L1.3 expert→tile 映射按专家优先

- 每个专家 `e` 的 tile 数为 `ceil(count_e / BM)`；tile 编号连续、专家优先（expert-major），**不允许一个 tile 跨两个专家**。
- 专家 `e` 的首 tile 用 exclusive 前缀和：`first_tile_e = Σ_{j<e} ceil(count_j / BM)`；末尾追加哨兵行，值为总 tile 数。
- 每个 tile 记录 `(expert, row_begin, row_end, tile_index)`；尾 tile 的 `row_end = min(row_begin + BM, count_e)`。
- 空专家也要占位到前缀和里（贡献 0 个 tile），不能从编号中删除，否则 tile 编号与专家 id 错位。

### L1.4 tile 表与路由表解耦

- 路由表（`send_*`/`route_to_send`）与 tile 表（`meta_expert_ids`/`meta_tile_num` 一类）分别构建；只构建当前消费者需要的表。
- tile 表的缓存键至少包含 `BM` 与路由身份（路由 generation 或发送序哈希）；键不匹配就重建，不要原地复用。
- 路由身份不变而 `BM` 变化时只重建 tile 表；两者都变时整表重建。
- tile 表只读消费，不在 GEMM 循环里修改；写者唯一（构建 phase 的 lane 0）。

### L1.5 FC1 与 combine 的 BM 对齐

- 前向 FC1 的 `BM` 必须等于 combine 阶段的 `BM`；否则 FC1 产出的行分组与 combine 的归约分组对不上。
- FC2 的 `BM` 可独立选择，但必须满足 L0C 预算，并在 sketch 中写明它与 FC1 的差异原因。
- 激活阶段按 FC1 的行分组进行；若激活改变行宽（`2F→F`），只改 `BN`/列索引，不改 `BM`。

### L1.6 wgrad 使用独立分块

- 权重梯度按 `(expert, chunk)` 划分，每个 chunk 有唯一写者；`chunk` 大小由 L0C 预算与归约深度决定。
- 输入梯度（`grad_fc1_output` 一类）的 `BM` 与 wgrad 的 `BM` 是**两个不同量**：输入梯度按 token 行分块，wgrad 按归约维分块；不要复用同一组 tile 常量。
- wgrad 的归约维分块要覆盖 `K/BK` 的整数段；尾段用 `min(BK, K - k0)`，不要越界读。
- split-wgrad 时，各 rank 只写自己负责的 `(expert, range)`；写完后由 owner 归约，非 owner 不重复写。

### L1.7 跨 rank 写的所有权

- 每个 `(expert, chunk)` 在任一时刻只能有一个 rank 写；所有权表在 host 规划阶段确定并下传，不在 kernel 内临时协商。
- 跨 rank 累加走“本地部分和 → 传输/拉取 → owner 累加”的链；owner 累加顺序固定（按 descriptor 序号），不做无序原子加。
- 最后一个跨 rank 写完成后不再插额外 barrier；但释放缓冲前必须确认所有 owner 已 consume。

## 自检清单

- [ ] L0A/L0B/L0C 三笔预算分别写出并校验。
- [ ] `BM*BN` 由 L0C 反解，`BN≥16`，tile 为 2 的幂。
- [ ] UB 预算含双缓冲/stage/临时张量；大 tile 带 `no-l0c`。
- [ ] 每专家 tile 数 `ceil(count/BM)`，tile 不跨专家，空专家占位，末行哨兵。
- [ ] tile 表缓存键含 `BM` 与路由身份；写者唯一。
- [ ] FC1 与 combine 的 `BM` 相同。
- [ ] wgrad 与输入梯度使用不同分块；`K/BK` 尾段不越界。
- [ ] 每个 `(expert, chunk)` 单写者，owner 累加顺序固定。
