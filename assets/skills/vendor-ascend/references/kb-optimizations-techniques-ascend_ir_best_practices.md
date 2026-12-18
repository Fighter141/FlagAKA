---
type: Optimization
title: Triton kernel 昇腾改写最佳实践案例集
description: AscendNPU-IR 官方最佳实践案例的写法修正集：逻辑核缩减到物理核、cmp 向量化改写、卡死的同步隔离选项、三类 UB 浪费的 MLIR 级成因、D-cache 无效地址、非负索引、mayDiscretememaccess 的版本差异与隐式转置。
tags: [task.optimization, topic.memory, topic.data_movement]
status: stable
sources:
- resource: https://gitcode.com/Ascend/AscendNPU-IR/blob/5146b5e7606833a5ece17ea9671e3c0f1d57afef/docs/source/zh_cn/user_guide/best_practice.md
  role: primary
created_at: '2026-11-06T08:33:38Z'
updated_at: '2026-12-08T06:48:00Z'
platforms: [a2, a3]
---


# Triton kernel 昇腾改写最佳实践案例集
用途：把 GPU 实现的 Triton 算子迁移到 NPU、或在 NPU 上新写 kernel 时，按“症状 → 写法修正”
直接使用的一组官方案例规则。每条规则都给出可照抄的改法；案例的完整上下文见固定 commit 的
《最佳实践案例》文档。
## 1. 性能类改写
### 1.1 缩减逻辑核数到物理核
基于 GPU 实现的 Triton 算子迁移到 NPU 时，通常发射的逻辑核数量远大于物理核，带来严重的启动及
调度开销。迁移时应调整 Tiling 策略缩减核数，**尽量使发射的逻辑核数量等于物理核**。典型改法是把
GPU 的二维 grid（batch × K-tile）改成一维 grid，把 K 维收进核内循环：
```diff
- # GPU
- grid = (B, triton.cdiv(K, BLOCK_K))
+ # NPU
+ grid = (triton.cdiv(B, BLOCK_B),)
```
### 1.2 cmp 操作向量化改写
改写模式（何时会被标量化、如何先转 `fp32`）见 [vec_cmp](../patterns/vec_cmp.md)，本节只留官方案例的
具体改法。`tl.load`/`tl.store` 的 `mask` 里的 cmp 大部分能被自动优化为 vec 操作，`tl.where` 里的
cmp 需要手动把比较对象转成 `fp32`：
```diff
-   xbar = tl.where(cols < N, X - mean, 0.0)
+   # change cols(i64) into cols_cmp(f32) to enable vector processing
+   cols_cmp = cols.to(tl.float32)
+   xbar = tl.where(cols_cmp < N, x - mean, 0.0)
```
标量退化的完整触发条件与规避模式见
[scalar_degradation_avoidance](scalar_degradation_avoidance.md)。
## 2. 功能类问题与处置
### 2.1 算子卡死/超时：先用编译选项隔离同步问题
算子卡死的部分原因与硬件同步相关（核内/核间同步或流水同步）。遇到卡死时，在调用 Kernel 时传入
以下入参修改二进制的同步逻辑做隔离验证：
编译选项全表见 [compile_params](compile_params.md)，本节只留隔离诊断的两个开关：

| 编译选项 | 数值 | 说明 |
|---|---|---|
| `inject_barrier_all` | `false`（默认） | 前端尝试打开为 `true`，若卡死消失，证明**核内同步**有问题；适用 `mix`/`aic`/`aiv` 三类 kernel |
| `inject_block_all` | `false`（默认） | 前端尝试打开为 `true`，若卡死消失，证明**核间同步**有问题；适用 `mix` 类 kernel |
注意：`varlen` 类算子若在 `seqlen` 中随机采样 `indice`，需保证 `indice` 严格递增且在
`[0, seqlen]` 范围内，入参不合理也会导致异常。
### 2.2 UB overflow 的三类典型成因（编译期可见）
通过阅读编译出的 MLIR 可以定位 UB 浪费：
| 案例 | 机制 | 教训 |
|---|---|---|
| argmax 先 32B 对齐再融轴 | `256x9x11xi8`（25344B）经对齐扩轴后在 UB 占 `256x32x11x1xi8`（90112B），是原始数据的 3.5 倍多 | 关注对齐扩轴与融轴顺序对 UB 的放大 |
| `not` 被翻译成 `(x\|-1)&(!(x&-1))` | 一次 `not` 申请 5 倍输入大小的 UB | 位运算的翻译可能引入冗余中间缓冲 |
| int64 输入的 `max_dim0` | PlanMemory 阶段为 `vreduce` 分配的 `temp_buffer` 在后续 lower 为 loop scalar 后并未使用，误报 UB overflow | int64 归约的临时空间规则与实际执行不一致 |
UB 不足时的通用规避：给 `load`/`store` 的数据加 `mayDiscretememaccess` 编译提示，使张量操作
退化为标量操作（用法见 3.2 节）。这条提示只在 UB overflow 处置时用：对确定性访存加它会限制
编译器优化，实测移除冗余 hint 可降约 25% 延迟（见
[general_ascend_experiences](../experiences/general_ascend_experiences.md) 的 exp_ascend_compile_hint_001）。

UB 排查的通用流程见 Triton-Ascend 调试指南的 UB 溢出章节。
## 3. 访存类写法
### 3.1 D-cache 读写错误：确认张量在 NPU 上
算子输入合法且属于同一个 device，但 `deviceID` 设置不正确会导致取不到数据、出现 D-cache
读写错误。错误写法与正确写法：
```python
A=torch.empty(shape, dtype)
```
```python
A=torch.empty(shape, dtype).npu()
```
### 3.2 非连续搬运扩轴与 `mayDiscretememaccess`
非连续搬运会导致 UB 内扩轴：以 `<Nx1xf32>` 为例，硬件尾轴要求 32B 对齐，`1xf32` 只有 4B，
实际会被扩轴到 `<Nx8xf32>`。无论何种原因导致 UB overflow，都可以加 `mayDiscretememaccess`
编译提示把张量操作退化为标量操作来回避。**注意接口位置随版本变化**：
`triton-ascend 3.2.0` 之前的版本：
```python
# 若为 load 操作，compile_hint 需加在加载出的 value 中
value = tl.load(pointer)
tl.compile_hint(value, "mayDiscretememaccess")

# 若为 store 操作，compile_hint 需加在被存入的 value 中
tl.compile_hint(value, "mayDiscretememaccess")
tl.store(pointer, value)
```
`triton-ascend 3.4.0` 之后的版本需要改成：
```python
# 若为 load 操作，compile_hint 需加在加载出的 value 中
value = tl.load(pointer)
tl.extra.cann.extension.compile_hint(value, "mayDiscretememaccess")

# 若为 store 操作，compile_hint 需加在被存入的 value 中
tl.extra.cann.extension.compile_hint(value, "mayDiscretememaccess")
tl.store(pointer, value)
```
### 3.3 访存索引用非负数 iter 参数
编译过程会分析并优化访存操作，若索引涉及复杂控制流（如 `for` 循环索引引入的访问越界），编译器
可能无法完全覆盖。**建议用非负数的 `for` 循环 iter 参数作为访存索引**，把负偏移折算进基点：
```python
for i_w in tl.static_range(W):
    p_yi = tl.make_block_ptr(x + bos * D, (T, D), (D, 1), (i_t * BT + i_w - W + 1, i_d * BD), (BT, BD), (1, 0))
```
（对比的错误写法是 `tl.static_range(-W+1, 1)` 直接把可能为负的 `i_w` 放进偏移。）
### 3.4 Load 隐式转置
加载或存储的同时完成转置（用 `tl.make_block_ptr` 的 `order`/`strides` 让内存访问模式隐含完成
维度交换），可省掉单独的转置 kernel 与额外显式重排：每个程序块处理输出 `B(K,M)` 的一个块，
从输入 `A(M,K)` 用交换后的步长加载对应转置块，`tl.load(..., boundary_check=(0, 1))` 防越界。
完整可运行样例见来源文档的“Load隐式转置”一节。
## 4. 适用范围与失效边界

相关卡：标量退化见 [scalar_degradation_avoidance](scalar_degradation_avoidance.md)，离散访存与
`mayDiscretememaccess` 见 [discrete_memory_access](../operator_optimization/discrete_memory_access.md)，
编译选项见 [compile_params](compile_params.md)。

- 文档标注本节内容仅适用于 **910B/910C 系列**；案例中的 UB 容量数字
  （如 192KB 限制）与同步选项行为以该范围为准，其他平台不要直接套用。
- `mayDiscretememaccess` 的接口位置在 3.2.0 与 3.4.0 之间发生过迁移（`tl.compile_hint` →
  `tl.extra.cann.extension.compile_hint`），是“扩展接口不具备兼容性”的实例；使用前按实际版本核对。
- 卡死隔离选项是诊断手段不是修复：选项打开后卡死消失只说明问题在同步注入，最终仍要修 kernel 的
  依赖与同步写法。

## 参考

- [best_practice.md](https://gitcode.com/Ascend/AscendNPU-IR/blob/5146b5e7606833a5ece17ea9671e3c0f1d57afef/docs/source/zh_cn/user_guide/best_practice.md)（primary）

