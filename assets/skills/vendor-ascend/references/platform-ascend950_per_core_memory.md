---
type: Concept
title: "Ascend950 每核存储容量与 UB 分配边界"
description: "每个 Vector 核的物理 UB 为 256 KiB。区分 GetCoreMemSize(UB) 的可用预算和 InitBuffer 分配边界，附 Bias Table（BT）、L1、L0A/L0B 及 SIMT 动态 UB 实测。"
tags: [task.implementation, topic.architecture, topic.memory, topic.tiling]
status: stable
sources:
  - resource: https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf
    role: primary
  - resource: https://gitcode.com/Ascend/triton-ascend/blob/c22984baa55e1506eadd7c72955d9bf669b1c959/third_party/ascend/backend/runtime/cv_autotune/hardware_consts.py
    role: implementation
  - resource: https://gitcode.com/cann/cannbot-skills/blob/bb96c9c595c7a8e96745d365291769dc48319c22/plugins-community/ascendc-port-orchestrator/kb/okf/runbooks/hardware/target-ascend950pr.md
    role: primary
  - resource: https://gitcode.com/cann/cannbot-skills/blob/bb96c9c595c7a8e96745d365291769dc48319c22/plugins-community/ascendc-port-orchestrator/kb/okf/reference/porter/handbook/roofline_model.md
    role: primary
  - resource: https://gitcode.com/cann/cannbot-skills/blob/bb96c9c595c7a8e96745d365291769dc48319c22/plugins-community/ascendc-port-orchestrator/kb/okf/runbooks/field-notes/build/pb-32-simt-dcache-shares-ub-tiling-must-reserve-40kb-or.md
    role: primary
created_at: "2026-09-22T04:15:00Z"
updated_at: "2026-11-30T02:33:56Z"
platforms: ["950"]
aliases: [hw/ascend950-per-core-memory]
---

# Ascend950 每核存储层次（PR/DT 共架构）[SPEC p25 表4-2]

> **[SPEC 引用说明]** 本卡中 `[SPEC pN §x 图y]` 标注指向[《昇腾 950 NPU 架构白皮书》官方公开版](https://public-download.obs.cn-east-2.myhuaweicloud.com/ascend/%E6%98%87%E8%85%BE950%20NPU%E6%9E%B6%E6%9E%84%E7%99%BD%E7%9A%AE%E4%B9%A6.pdf)（SHA-256 `ece3405e6a17fabdd462338fb94266558649a6407a2f28008403211387b3a927`；页码按 PDF 文件页序、从 1 开始）。该标注表示该字段属"厂商主张"证据层（非实测、非承诺）；可实测核对的内容以各卡 `[MEASURED]` 标注与正文数据为准。


| 存储 | 容量 | 来源 |
|---|---|---|
| L1 Buffer | **512 KB / AI Core** | [SPEC p25] |
| L0A Buffer | **64 KB / AI Core** | [SPEC p25] |
| L0B Buffer | **64 KB / AI Core** | [SPEC p25] |
| L0C Buffer | **256 KB / AI Core** | [SPEC p25] |
| **Unified Buffer (UB)** | **256 KiB / Vector 核（AIV）**，每个 AI Core 的两个 AIV 合计 512 KiB | [SPEC p17 图4-1、p25 表4-2] |
| CPU L1 Cache | 64 KB / CPU Core | [SPEC p25] |
| CPU L2 Cache | 1 MB / CPU Core | [SPEC p25] |
| L3 Cache | 4 MB / CPU Cluster | [SPEC p25] |

## Vector 核的 UB 与 tiling 预算

每个 AIV 有 **256 KiB（262144 字节）物理 UB**。tiling 以目标平台 `GetCoreMemSize(UB)` 返回的**可用字节数**为上限，该值可以小于或等于 256 KiB。差额可能用于寄存器溢出、编译器临时空间等，具体用途取决于实现。

在 Ascend950PR_9579、CANN 9.1.0 的普通 Vector 核探针中，接口返回 253952 字节（248 KiB）。单个 `InitBuffer` 分配 262144 字节后整段数据可写回，262176 字节时报 507035。预先分配 65536 字节，可写边界也随之减少 65536 字节。做算子预算时仍取接口值。

同版本 950PR 上，使用 SIMT VF 的直启探针通过 `DYN_UBUF` 请求动态 UB。设备侧 `GetRuntimeUBSize()` 随请求值变化，最大获准 221184 字节；该次单缓冲可写到 229376 字节。普通 Vector 对照组分别为 253952 和 262144 字节。不同启动方式应分别核对接口与布局。[SIMT DCache 预留案例](../../../ops/ascendc/runbooks/compilation/pb_32_simt_dcache_shares_ub_tiling_must_reserve_40kb_or.md)

## Cube 本地存储的分配边界

Ascend950PR_9579、CANN 9.1.0 的 Cube 探针分别改变 Bias Table、L1 和 L0 操作数缓冲的占用量，以流同步和输出数据共同判定边界。

| 存储 | 结果正确的上界 | 相邻的失败点 |
|---|---:|---|
| BT（Bias Table） | 4096 B，可装入 1024 个 fp32 偏置 | 4160 B 失败；起始偏移 2048 B 时剩余容量相应减半 |
| L1 | 524288 B，两块同时占用时也按总字节数计 | 末端到 524352 B 被拒绝 |
| L0A、L0B | 各 65536 B，分开扫描，bf16、int8 的字节边界相同 | 各自到 66048 B 均被拒绝；L0A 请求 131072 B 的一次探针同步成功但输出有误 |

复核时分别记录接口报告、同步结果和回读值。2026-08-24 的普通 Vector 探针在预占 65536 B 后，单缓冲 196608 B 首尾哨兵正确，196640 B 被拒绝（507035）。次日的 SIMT 直启探针将 `DYN_UBUF` 设为 65536 / 131072 / 221184 B，设备回传的可用量与请求逐项相同，分别在 73728 / 139264 / 229376 B 通过尾部读写，再加 32 B 均失败。Cube 对照中，把两个 L1 操作数并排放置，各占 262144 B，输出逐位正确；第二块增至 327680 B 时被拒绝。L0A/L0B 分开扫描，固定另一侧，bf16 与 int8 在同样的字节边界通过或失败。

相关：[950DT 主卡](target_ascend950dt.md)、[950PR 平台卡](target_ascend950pr.md)、[NPU 存储模型](npu_memory_model.md)、[roofline 模型](../../../ops/ascendc/concepts/roofline_model.md)。
