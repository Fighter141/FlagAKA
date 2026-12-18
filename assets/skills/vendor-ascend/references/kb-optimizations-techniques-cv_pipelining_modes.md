---
type: Optimization
title: CV 流水模式选择：Unroll 与 Preload（Skew）
description: MIX kernel（Cube+Vector）多依赖循环的 CV Pipelining 两种模式：Unroll（标准场景）与 Preload/Skew（FlashAttention 类 CV 融合）的选择依据、编译选项表（cv-pipeline-mode/enable-preload/lazy-loading/流水深度）、kernel 写法约束与 UB 代价。
tags: [task.optimization, topic.parallelism, topic.memory]
status: stable
sources:
- resource: https://gitcode.com/Ascend/AscendNPU-IR/blob/5146b5e7606833a5ece17ea9671e3c0f1d57afef/docs/source/zh_cn/developer_guide/features/cv_pipelining.md
  role: primary
created_at: '2026-11-06T08:48:36Z'
updated_at: '2026-12-09T01:52:49Z'
platforms: [a2, a3, '950']
---


# CV 流水模式选择：Unroll 与 Preload（Skew）
适用平台：910B/910C/950 系列。触发条件：编写的 MIX kernel（同时含 Cube
矩阵计算与 Vector 计算）中存在多个 Cube/Vector 指令相互依赖的循环（如 FlashAttention 类算子），
需要通过 CV Pipelining 让两种核并行起来。
## 1. 两种流水模式怎么选
| 模式 | 特点 | 适用场景 |
|---|---|---|
| Unroll 模式 | 按配置 depth 对原循环 unroll，为各 Work Item 生成内层循环 | 标准 CV 流水场景 |
| Preload 模式 | 采用 Skew 方式，通过迭代偏移实现跨迭代重叠执行 | FlashAttention 等 CV 融合场景 |
Preload 模式原理：把原始循环中的 Cube/Vector 计算组织为多个 Preload stage，使不同迭代的数据
搬运和计算交错调度；通过提前执行后续迭代的数据加载，隐藏访存与同步延迟，提高 C/V 核利用率。
各代码段通过 `scope` 封装并标记 `preload_num`，表示相对最终消费阶段提前的物理循环拍数。
Preload 变换后的 IR 形态（以 950 为例，逐字来自来源文档）：

```mlir
    if 0 <= %i < N {
        scope.scope {no_inline, hivm.loop_core_type = #hivm.tcore_type<CUBE>, hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32} {
            %c_i = Cube() -> buffer0[%i % 2]
        }
    }
    %ii = %i - 1
    if 0 <= %ii < N {
        scope.scope {no_inline, hivm.loop_core_type = #hivm.tcore_type<VECTOR>, hivm.max_preload_num = 4 : i32, hivm.preload_num = 2 : i32} {
            %v_ii = Vector(buffer0[%ii % 2]) -> buffer1[%ii % 2]
        }
    }
```

读法：循环上界变成 `N + max_preload_num`；各 stage 按 `%i - (max_preload_num - 1 - preload_num)`
偏移回它实际消费的迭代——上例 `preload_num=3` 消费 `%i`、`preload_num=2` 消费 `%i-1`（来源文档的
完整示例还有 `preload_num=1`→`%i-2`、`preload_num=0`→`%i-3`）。即 `preload_num` 越大排得越靠前、
消费的迭代越新；不要按 `%i - preload_num` 读，会与示例错位；
写 kernel 时不需要手写这个形态——它由 `--cv-pipeline-mode=Skew`（或 `--enable-preload`）自动生成，
这里给出是为了能在 IR dump 里识别 Preload 是否生效。
## 2. 编译选项
| 选项 | 默认值 | 含义 |
|---|---|---|
| `set-workspace-multibuffer` | 2（RegBase） | 软件流水的阶段数，同时也是 Multi-Buffering 的数量。`--cv-pipeline-mode=Off` 时强制为 0。**注意这是编译选项**；[cv_pipeline_optimization](cv_pipeline_optimization.md) 里的 `set_workspace_multibuffer` 是 launch 参数，同名不同层，不要混用 |
| `--enable-lazy-loading` | false | 开启 CV Pipelining 中的 Lazy Load，允许把 Load、ND2NZ op 克隆到多个 Work Item，减少中间 buffer 扩展 |
| `--set-depth-in-unroll-mode` | -1 | Unroll 模式下指定流水深度 |
| `--cv-pipeline-mode` | Unroll | CV 流水模式：`Off`/`Unroll`/`Skew`，`Skew` 对应 Preload 模式 |
| `--enable-preload` | false | 开启 Preload 模式，等价于 `--cv-pipeline-mode=Skew` |
也可以只给指定 tensor 开 Lazy Load（算子侧编译提示）：
```python
extension.compile_hint(t, "cv_pipeline_lazy_load", True)
```
## 3. 写 kernel 时的使用约束
1. 支持 Pipeline 处理的循环中，仅 `scf.for` 与 `scf.if` 可包含 region/block，且其 region 内部
   只允许存在 cube 或 vector 指令；
2. 迭代间的数据依赖必须能拆分到各自独立的 Work Item：
   - **无法开启**：`v0` 与 `v1` 无法提取到同一 Work Item（中间有 Cube 依赖），同时参数 `arg0`
     由 `v1` 定义却被 `v0` 使用；
   - **可正常生效**：Cube 未使用 `v0` 时，`v0` 可下沉到 `v1` 所在 Work Item。
## 4. 代价与调优
CV Pipelining 使用 Multi-Buffering，会让部分 UB 空间占用更多——需要根据实际场景调整流水阶段数
达到最好性能；UB 紧张时先减小 tiling 分块，再考虑关流水（溢出回退行为见
[multi_buffer](../../apis/ir/memory_management/multi_buffer.md)）。
## 5. 失效边界
- 适用产品以来源文档标注为准（910B/910C/950）；选项默认值按 RegBase 架构给出。
- Preload 模式当前已支持 per-loop depth、Preload 回滚、嵌套 for 循环与 NormalizeMatmul 计数器
  兼容；更复杂的跨迭代依赖仍属未支持场景，遇到时按第 3 节约束改写 kernel。
- 流水是否生效以 IR dump 中是否出现带 `preload_num` 的 `scope`（Preload）或循环按 depth 展开
  （Unroll）为准，不以“编译通过”为准。

## 参考

- [cv_pipelining.md](https://gitcode.com/Ascend/AscendNPU-IR/blob/5146b5e7606833a5ece17ea9671e3c0f1d57afef/docs/source/zh_cn/developer_guide/features/cv_pipelining.md)（primary）

