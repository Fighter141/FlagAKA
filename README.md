# FlagAKA：面向国产多卡的 FlagGems Triton 算子生成与持续知识沉淀底座

> **配套独立算子产物与真机评测结果仓（仿 `alibaba-atrex-kernels`）**：[**Fighter141/flag-aka-kernels**](https://github.com/Fighter141/flag-aka-kernels)（首批验证算子及其昇腾 910C 14 卡对比评测数据统一沉淀于该产物仓）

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
│   ├── gpu_wiki/                    # 通过 AKA 原生 6+9 道门禁校验的本地国产卡 GPU-Wiki (hardware_wiki 94 条 + kernel_wiki 1,485 条)
│   ├── reference_samples/           # 从 FlagGems 四卡后端提取的黄金参考样本
│   └── extracted_manifests/         # 四卡定制算子清单与 CANNBot/AKG/FlagOS-OP 知识入库清单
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
| **华为昇腾 (`ascend`)** | `_ascend` | `torch.npu` (`PrivateUse1` + `AutogradPrivateUse1`) | `ASCEND_RT_VISIBLE_DEVICES` | Ascend 910C (`Ascend910_93xx` Atlas A3) / 910B (Atlas A2) / 950PR & 950DT (Atlas A5) / 310P |
| **昆仑芯 (`kunlunxin`)** | `_kunlunxin` | `torch_xmlir` (`cuda` / `xpu`) | `XPU_VISIBLE_DEVICES` | Kunlunxin P800 |
| **寒武纪 (`cambricon`)** | `_cambricon` | `torch.mlu` (`PrivateUse1` + `AutogradPrivateUse1`) | `MLU_VISIBLE_DEVICES` | Cambricon MLU590 |
| **平头哥真武 (`thead`)** | `_thead` | PPU HGCC / SDK (`cuda`) | `CUDA_VISIBLE_DEVICES` + `PPU_SDK=1` | Zhenwu ZW810E / ZW-M890P |

---

## 快速开始

```bash
# 0. (可选) 拉取 9 个上游开源仓库到 third_party/ 以重新执行离线知识抽取或 AKA 内核联调
bash tools/clone_sources.sh

# 1. 查看四类国产卡运行时与隔离环境变量绑定
python3 -m flag_aka.cli vendors

# 2. 检索本地国产卡 GPU-Wiki 硬件档案（含 spec-sheet / 跨代 deltas_vs / HiVM 指令）与 CANNBot+AKG 调优/排障卡片
python3 -m flag_aka.cli query-wiki --vendor ascend910c --hardware
python3 assets/gpu_wiki/tools/query_hardware.py --product ascend910c --vs ascend950 --human
python3 assets/gpu_wiki/tools/query_hardware.py --instruction hivm.hir.load --human
python3 -m flag_aka.cli query-wiki --vendor ascend910c --query "broadcast ub" --brief

# 3. 初始化多分支 FlagGems 厂商后端算子开发 Campaign（支持 --arch ascend910c / ascend910b / ascend950）
python3 -m flag_aka.cli init-campaign --vendor ascend910c --op rms_norm --category norm --lineages 2 --campaign-id demo_ascend910c_rmsnorm

# 4. 对候选分支提交执行 31 项红线审计 + 硬件隔离评测 + 补丁导出
python3 -m flag_aka.cli audit --campaign-dir campaigns/demo_ascend_rmsnorm --lineage t0000 --commit HEAD

# 5. 挖掘评测轨迹中的踩坑修复与提速规律，经 Wiki Gate 沉淀回本地 GPU-Wiki 与厂商 Skill
python3 -m flag_aka.cli distill --campaign-dir campaigns/demo_ascend_rmsnorm

# 6. 运行本地单元测试与 GPU-Wiki 完整性门禁
python3 -m unittest discover -s tests -v
python3 assets/gpu_wiki/tools/check_hardware_wiki.py
python3 assets/gpu_wiki/tools/check_kernel_wiki.py --full
```

> 算子产物交付、Wheel 门禁测试及昇腾 910C 多卡公平对比评测报告请参见配套产物仓：[`Fighter141/flag-aka-kernels`](https://github.com/Fighter141/flag-aka-kernels)。

## License

Apache License 2.0. See [LICENSE](LICENSE).
