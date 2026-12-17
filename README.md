# FlagAKA：面向国产多卡的 FlagGems Triton 算子生成与持续知识沉淀底座

> **配套独立算子产物仓（仿 `alibaba-atrex-kernels`）**：[**Fighter141/flag-aka-kernels**](https://github.com/Fighter141/flag-aka-kernels)

`FlagAKA` 基于开源 **Atrex Kernel Agent (`alibaba-atrex-kernel-agent` v0.4.1)** 的多分支探索、硬件卡槽隔离调度与 `Supervisor` 独立审计治理机制，解耦底层 `torch.cuda` 默认假设并直连 **FlagGems `runtime` 跨芯片设备抽象层**；同时离线抽取融合 **FlagGems / flagos-skills / FlagOS-OP / CANNBot 三仓 / MindSpore AKG** 交付红线与异构硬件经验，面向 **华为昇腾 (`ascend`)、昆仑芯 (`kunlunxin`)、寒武纪 (`cambricon`)、平头哥 (`thead` / PPU)** 四类国产加速卡提供统一、可持续自建经验的 Triton 算子生成与沉淀底座。

---

## 仓库目录结构

```text
FlagAKA/
├── flag_aka/
│   ├── vendors.py                   # 四类国产芯片规范、设备名映射与可见性隔离环境变量注册表
│   ├── cli.py                       # 统一命令行入口 (vendors / extract / query-wiki / init-campaign / audit / distill)
│   ├── extractors/                  # 离线双轨知识抽取器 (剥离云端 MCP 依赖，生成 Skills 与 GPU-Wiki)
│   ├── runtime_bridge/              # 零 torch.cuda 硬编码跨卡执行器、2-Pass 哨兵校验、ABBA 冷缓存计时与 AKA 插件
│   ├── redlines/                    # 31 项 FlagGems 结构红线与芯片编译器 AST 门禁 (RedlineChecker)
│   ├── workspace/                   # 多分支 FlagGems 后端工作区与 Exact-Commit Supervisor 审计器
│   ├── knowledge/                   # 实测轨迹挖掘器 (LineageTraceMiner)、Wiki 门禁与 Skill 反哺飞轮
│   └── exporter/                    # 向独立产物仓 flag-aka-kernels 导出验收算子与 PROVENANCE 溯源元数据
├── assets/
│   ├── skills/                      # 离线沉淀的 flaggems-delivery-standard 与 vendor-{ascend,kunlunxin,cambricon,thead}
│   ├── gpu_wiki/                    # 通过 AKA 原生 9 道门禁校验的本地国产卡 hardware_wiki + kernel_wiki (866 条记录)
│   ├── reference_samples/           # 从 FlagGems 四卡后端提取的黄金参考样本
│   └── extracted_manifests/         # 四卡 1,660 个定制算子与调优参数分布清单
├── benchmarks/
│   ├── aten5_npu_evaluator.py       # 5 个 PyTorch ATen 算子四模态派发拦截、零拷贝视图/微分与 ABBA 冷缓存评测器
│   ├── run_aten5_benchmark.py       # 多 NPU 并行盲盒公平对比调度器 (Vanilla Codex vs FlagAKA)
│   └── results/                     # 昇腾 910C 14 卡真机实测结果摘要 (summary.json) 与胜出算子快照
├── tools/
│   ├── clone_sources.sh             # 一键拉取 9 个上游开源参考仓至 third_party/
│   ├── extract_delivery_standards.py
│   ├── extract_chip_knowledge.py
│   └── export_aten5_to_kernel_repo.py
└── tests/
    └── test_flag_aka_e2e.py         # 全链路单元测试 (四卡隔离、AKA 内核挂载、红线审计、多分支晋升与知识蒸馏)
```

---

## 支持的四类国产硬件后端

| 国产芯片厂商 (`vendor`) | FlagGems 后端目录 | PyTorch 设备接口 / 派发键 | 物理卡槽隔离环境变量 | 本地沉淀代表产品 |
| :--- | :--- | :--- | :--- | :--- |
| **华为昇腾 (`ascend`)** | `_ascend` | `torch.npu` (`PrivateUse1` + `AutogradPrivateUse1`) | `ASCEND_RT_VISIBLE_DEVICES` | Ascend 910B / 910C / 950 |
| **昆仑芯 (`kunlunxin`)** | `_kunlunxin` | `torch_xmlir` (`cuda` / `xpu`) | `XPU_VISIBLE_DEVICES` | Kunlunxin P800 |
| **寒武纪 (`cambricon`)** | `_cambricon` | `torch.mlu` (`PrivateUse1` + `AutogradPrivateUse1`) | `MLU_VISIBLE_DEVICES` | Cambricon MLU590 |
| **平头哥真武 (`thead`)** | `_thead` | PPU HGCC / SDK (`cuda`) | `CUDA_VISIBLE_DEVICES` + `PPU_SDK=1` | Zhenwu ZW810E / ZW-M890P |

---

## 昇腾 910C 多卡公平对比评测结果（`Codex gpt-6.3-astra`，严格同预算 6 次 NPU 评测）

在 14 张空闲昇腾 910C NPU（13 张并行探索卡 + 1 张独立裁判卡 Slot 13，CANN 9.0.0 + PyTorch 2.10 + FlagTree Triton 3.5.1）上，锁定同一模型 `gpt-6.3-astra` 与同等 **6 次 NPU 评测预算**，对 5 个零起点 ATen 算子进行盲盒对比：

| 目标算子 | Vanilla Codex (`1×6` evals) | FlagAKA Gen-1 (`2×3` evals, 静态开源知识) | FlagAKA Gen-2 (`2×3` evals, 自动沉淀首轮真机踩坑后) |
| :--- | :---: | :---: | :---: |
| `aten.broadcast_to` | ⚠️ 仅 Python `expand` (`triton=False`) | ❌ 触发 FlagTree 3.5 `shmem` 循环编译缺陷 | ✅ **Holdout + Triton + 31 红线全通** |
| `aten.split_with_sizes` | ❌ 未完成 `_FULL_CONFIG` 注册 | ❌ 触发 FlagTree 3.5 `shmem` 循环编译缺陷 | ✅ **Holdout + Triton + 31 红线全通**（双分支全通，择优提速 **35.8x**） |
| `aten.narrow` (`.default` + `.Tensor`) | ❌ 微分视图报错 | ⚠️ Dev 全通，Holdout 负 Tensor 索引偏移 | ✅ **Holdout + Triton + 31 红线全通**（双分支全通） |
| `aten.broadcast_tensors` | ⚠️ 仅 Python `expand` (`triton=False`) | ❌ 触发 FlagTree 3.5 `shmem` 循环编译缺陷 | ✅ **Holdout + Triton + 31 红线全通**（双分支全通） |
| `aten.__and__` (`.Tensor` + `.Scalar`) | ❌ Triton 指针编译失败 | ✅ **Holdout + Triton + 31 红线全通** | ✅ **Holdout + Triton + 31 红线全通**（含 `uint8 -> view(int8)`） |
| **真实 Triton 核 + Holdout + 红线总通过率** | **0 / 5 (0%)** | **1 / 5 (20%)** | **5 / 5 (100%)** |

> 全部 5 个胜出昇腾 910C 算子已通过 `tools/export_aten5_to_kernel_repo.py` 导出至独立产物仓 [`Fighter141/flag-aka-kernels`](https://github.com/Fighter141/flag-aka-kernels)，并在真机通过 Wheel 安装门禁测试（`47 passed, 0 failed`）。

---

## 快速开始

```bash
# 0. (可选) 拉取 9 个上游开源仓库到 third_party/ 以重新执行离线知识抽取或 AKA 内核联调
bash tools/clone_sources.sh

# 1. 查看四类国产卡运行时与隔离环境变量绑定
python3 -m flag_aka.cli vendors

# 2. 检索本地国产卡 GPU-Wiki 硬件档案与排障/调优卡片
python3 -m flag_aka.cli query-wiki --vendor ascend --hardware
python3 -m flag_aka.cli query-wiki --vendor ascend --query "shmem range" --brief

# 3. 初始化多分支 FlagGems 厂商后端算子开发 Campaign
python3 -m flag_aka.cli init-campaign --vendor ascend --op rms_norm --category norm --lineages 2 --campaign-id demo_ascend_rmsnorm

# 4. 对候选分支提交执行 31 项红线审计 + 硬件隔离评测 + 补丁导出
python3 -m flag_aka.cli audit --campaign-dir campaigns/demo_ascend_rmsnorm --lineage t0000 --commit HEAD

# 5. 挖掘评测轨迹中的踩坑修复与提速规律，经 Wiki Gate 沉淀回本地 GPU-Wiki 与厂商 Skill
python3 -m flag_aka.cli distill --campaign-dir campaigns/demo_ascend_rmsnorm

# 6. 运行本地单元测试与 GPU-Wiki 完整性门禁
python3 -m unittest discover -s tests -v
python3 assets/gpu_wiki/tools/check_kernel_wiki.py --full
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
