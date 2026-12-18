---
type: Optimization
title: max_autotune 调优空间展开与参数支持矩阵
description: Triton-Ascend max_autotune 按 kernel_type 把基础 Config 与调优参数空间做笛卡尔积展开，再交给标准 autotune 选优；含参数支持矩阵、取值优先级、配置数量公式与不支持参数被静默忽略的边界。
tags: [task.optimization, topic.tiling, topic.compilation]
status: stable
sources:
- resource: https://github.com/triton-lang/triton-ascend/blob/ae07d3d13917a53300bb74127604242f7bf02f2e/docs/zh/max_autotune_guide.md
  role: primary
- resource: https://github.com/triton-lang/triton-ascend/blob/ae07d3d13917a53300bb74127604242f7bf02f2e/README_zh.md
  role: supporting
created_at: '2026-11-06T08:33:41Z'
updated_at: '2026-12-09T01:52:49Z'
platforms: [a2, a3, '950']
---


# max_autotune 调优空间展开与参数支持矩阵
触发条件：已知 Tiling 参数空间（`BLOCK_M`/`BLOCK_N` 等），但还需要联合调优 Ascend 编译参数
（`num_stages`、multi-buffer 档位、CV balance、mix loop 切分）时，用 `max_autotune` 代替手工枚举
`triton.Config` 列表。
## 1. 机制：先展开调优空间，再交给标准 autotune
`max_autotune` 是 `@triton.autotune` 的扩展装饰器。它先调用 `get_max_configs`，把每个基础配置与
调优参数空间做笛卡尔积展开，再把展开后的配置列表交给标准的 `@triton.autotune` 完成 benchmark、
选优和缓存。由此得到三条可直接使用的结论：
- `@triton.autotune` 支持的参数（`key`、`prune_configs_by`、`reset_to_zero` 等）在 `max_autotune` 中同样有效；
- `max_autotune` 额外增加 `kernel_type` 参数与 `**tuning_params` 调优参数空间；
- 装饰器必须从 Ascend backend 模块单独导入，不能从 `triton.language` 取。
```python
from triton.backends.ascend.runtime import max_autotune
```
## 2. 基本用法与配置数量
```python
import triton
import triton.language as tl
from triton.backends.ascend.runtime import max_autotune


@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_M': 128, 'BLOCK_N': 128}, num_stages=2),
        triton.Config(kwargs={'BLOCK_M': 64, 'BLOCK_N': 256}, num_stages=2),
    ],
    key=["M", "N"],
    kernel_type="mix",
    # 额外的调优参数，每个值必须是列表
    enable_hivm_auto_cv_balance=[True, False],
    tile_mix_vector_loop=[2, 4],
)
@triton.jit
def kernel(
    a_ptr,
    b_ptr,
    M,
    N,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    **META
):
    ...
```
上例展开后的配置数量为 32 个：基础配置 2 个 × `enable_hivm_auto_cv_balance`（2）×
`tile_mix_vector_loop`（2）× `set_workspace_multibuffer` 默认值（2）× `tile_mix_cube_loop`
默认值（2）。`kernel_type="mix"` 支持的参数较多，未显式提供的参数会用默认值参与展开；若希望某个
参数不参与展开，在基础 `Config` 的 `kwargs` 中把它的值固定下来即可。

> 来源勘误：上游指南的同一示例未给基础配置设置 `num_stages`。固定版本（`ae07d3d1`）中
> `triton.Config` 默认 `num_stages=3`，而 `get_max_configs` 对 `num_stages` 的合法值校验只接受
> `[1, 2]`；不显式固定时展开直接 `raise Invalid value for 'num_stages': [3]`。本卡示例已修正为
> 显式 `num_stages=2`（固定后该参数为 ×1 因子，不影响上面的 32 配置计数）。
## 3. `kernel_type` 与参数支持矩阵

各 `kernel_type` 支持的调优参数、默认值与有效值见
[max_autotune_kernel_type](../../apis/max_autotune_kernel_type.md)，本卡不重复该矩阵。
展开时未在 `**tuning_params` 里指定的参数，按该矩阵的默认值列表参与笛卡尔积。

## 4. 取值优先级与展开公式
调优参数的取值优先级由高到低为：
1. `**tuning_params` 中显式传入的候选值列表；
2. 基础 `Config` 的 `kwargs` 中已存在的同名参数（固定为该值，转成单元素列表）；
3. 内部默认值表。
展开后的配置数量等于：基础配置数量 × Π（每个调优参数的列表长度）。例如 2 个基础配置，三个参数
的列表长度分别为 2、3、2，则展开为 24 个配置。希望某参数不参与展开时，直接在基础配置中固定：
```python
@max_autotune(
    configs=[
        triton.Config(kwargs={'BLOCK_M': 128, 'enable_ubuf_saving': False}),
    ],
    key=["M", "N"],
    kernel_type="vector",
    num_stages=[1, 2],
    # enable_ubuf_saving 已在基础配置中固定为 False，不会使用默认值 [True]
)
@triton.jit
def kernel(...):
    ...
```
## 5. 与 `configs=[]` 自动 Tiling 的取舍
| 特性 | `max_autotune` | `@triton.autotune(configs=[])` |
|---|---|---|
| Tiling 参数生成 | 需要在基础配置中指定 | Ascend backend 自动生成 |
| 编译参数调优 | 通过 `tuning_params` 展开 | 通过 `hints` 参数传入 |
| 适用场景 | 明确知道 Tiling 参数空间，需要调优编译参数 | 希望 Tiling 参数也自动生成 |
两者都依赖 Ascend backend 扩展；`max_autotune` 解决的是“编译参数空间怎么批量枚举”，
`configs=[]` 解决的是“Tiling 参数怎么自动生成”，不互为替代。
## 6. 注意事项与失效边界
- **不支持的参数被静默忽略**：向当前 `kernel_type` 传入不支持的参数会产生警告并忽略该参数，配置里
  不会报错，容易误以为已生效：
```python
# 警告：tile_mix_vector_loop 不支持 kernel_type="vector"
@max_autotune(
    configs=[...],
    key=["M"],
    kernel_type="vector",
    tile_mix_vector_loop=[2, 4],  # 将被忽略并产生警告
)
@triton.jit
def kernel(...):
    ...
```
- **参数值必须是列表或元组且非空**：写成 `enable_hivm_auto_cv_balance=True` 会触发验证错误。
- **配置数量是乘积**：参数空间越大，首次调优时间越长，应按实际需要收敛维度。
- 失效边界：导入路径（当前为 `triton.backends.ascend.runtime`）、参数名、默认值、支持矩阵与优先级
  规则都随 Triton-Ascend 版本变化，本文取值来自固定 commit 的官方使用指南；跨版本使用前须重新
  核对 `get_max_configs` 的实现与默认值表。
- 验证方式：用 `TRITON_DEBUG=1` 观察实际展开出的配置数量与选中的配置，与本文公式对照；不依赖
  “装饰器没报错”推断参数已生效。
- 版本边界（与既有卡的冲突说明）：[autotune_on_npu](autotune_on_npu.md)（来源钉在旧 commit）断言 NPU 上 `num_stages`/`num_warps`“不使用”；本卡来源（`ae07d3d1`）里 `num_stages` 是 `max_autotune` 的有效调优参数（默认 `[2]`、有效 `[1,2]`）。两者是版本演进差异：旧结论在其 commit 下仍成立，新代码按本卡。
- 来源 host 说明：本卡来源页只存在于 `github.com/triton-lang/triton-ascend`（固定 commit），gitcode 镜像停留在旧版本，故未重钉。

## 参考

- [max_autotune_guide.md](https://github.com/triton-lang/triton-ascend/blob/ae07d3d13917a53300bb74127604242f7bf02f2e/docs/zh/max_autotune_guide.md)（primary）
- [README_zh.md](https://github.com/triton-lang/triton-ascend/blob/ae07d3d13917a53300bb74127604242f7bf02f2e/README_zh.md)（supporting）

