---
name: triton-simulator-optimizer
description: >
  Triton-Ascend 算子的 simulator 采集与性能归因技能（真实 case 驱动、指令级证据）。
  本 skill 一体两段：**采集层**先在真实 NPU 上探测各 case 实际发射的 @triton.jit kernel，
  为每条 dispatch 路径选工作量中位数的真实 case，按策略 A 窗口采集 → B 冻结单迭代工作量
  只缩 program 数与迭代次数并强制复验 → C 只缩分核维度（4 核/单核）阶梯采集；逐 kernel
  collect.sh、多 kernel collect_all.sh，最后 build_sim_index.py 产出 sim_index.json 总清单
  （真实 workload ↔ 仿真产物映射 + 跨轮 comparability），roundsN 轮次版本化。
  **分析层**消费同指纹产物做三维度归因：①空泡（busy ≥95% + C/V 掩盖 + 无★阻塞才收敛，
  未达则空泡交集定位 → 存储层级 → 编译选项查表 + IR 取证，编译器证据充分时按 blocked/
  未收敛停止并输出《编译器需求单》）；②草图冗余（ceiling sketch + 逐变量冗余清单）；
  ③峰值缺口（逐 pipe 语义量 vs 理论速率对拍，缺口 >10% 归因七类）。上板 pipe 占比仅供
  总表展示，bound 以仿真 ratio 为准；上板 SCALAR >30% 触发 IR 标量降级分析。
  产出「一主两子」报告 + kernel_verdicts 跨轮登记 + archive check 归档自检；全部数据由
  脚本产 JSON，报告禁止转录计算。本 skill 只读被测算子：不改代码、修复落地走
  triton-latency-optimizer。触发：需要 simulator 采集数据包、定位 performance 瓶颈、
  Phase 4 每轮归因、判断 bound 是否转移时使用。
---

# Triton Simulator 采集与性能归因

## 角色定位

本 skill 是 Triton-Ascend 算子的 **simulator 采集 + 性能归因** 一体化技能，与
`triton-latency-optimizer`（优化技术 owner）严格分工：

- **本 skill**：采集（真实 case 探测、策略 A/B/C、数据包与清单）+ 解析（pipe 占比、
  热源码行）+ 三维度归因（空泡 / 草图冗余 / 峰值缺口）+ 报告与归档自检。
  **只读被测算子，不改代码，不定义优化技术。**
- **triton-latency-optimizer**：优化技术的唯一 owner；本 skill 只产出归因报告，不定义优化技术，
  但其**编号可被引用**：症状 → 编号的映射见 `references/optimization-point-map.md`，
  编号值以 `triton-latency-optimizer/references/Index.md` 为准（不新增、不重排），
  修复落地由调用方交给 latency-optimizer。

核心原则：**真实负载，先测再断。** 仿真对象必须是真实测试 case 的典型代表（而非随手构造的
mini 几何）；结论必须有指令级或 IR 证据，数据不齐时如实标注，不补齐、不推断。

## 两路数据与三维度

| 数据路 | 来源 | 回答的问题 |
|---|---|---|
| 上板 msprof CSV（秒级，采集层 C1 直接执行） | task_duration_us → kernel 排序；pipe 占比表 → 总表展示 | kernel 按耗时选择；pipe 占比**仅供参考**，不构成归因依据 |
| 仿真 trace.json（指令级，采集层 C3 由本 skill 采集） | **busy（稳态占比与空闲）/ 掩盖矩阵 / WAIT_FLAG 等待关系 / 空泡区间** | 空泡从哪来、谁在等谁 |
| IR（ttir / ttadapter / last_pass.mlir，采集层 C2 同指纹采集） | 标量降级形态 / 多缓冲结构 / pass 卡点 | 编译器把 kernel 编成了什么 |

三维度分析剩余优化空间（优先级：空泡 > 草图冗余 = 峰值缺口）：

1. **空泡**：busy（稳态，剔除 prologue）≥95% + C/V 掩盖达成 + 无★阻塞点才收敛；未达 → 定位缺失掩盖对 → 存储层级 → 编译选项查表 + IR 取证。编译器证据充分时可按「blocked/未收敛停止」输出《编译器需求单》，不得记为 converged 或 exhausted；
2. **草图冗余**：同指纹 TTIR 逻辑搬运量 vs 任务语义必需量，直接判定无冗余 / 存在冗余 / 口径异常 / 待确认；存在冗余且确认可去除后才进建议；
3. **峰值缺口**：逐 pipe 语义必需量 vs 理论速率对拍，缺口 >10% 归因七类（跳读 / burst 不足 / 地址不对齐 / i64 emu / L2 命中率低 / 他 pipe 拖后腿 / 队列深度）。

## 采集流程（强制顺序）

```
0. 全 kernel dispatch执行路径枚举门禁（硬门禁）（dispatch_kernel_enumerate.py）
1. 环境准备
2. 真实 case 执行路径探测（dispatch_probe.py → sim_dispatch_matrix.json）
3. 典型 case 选择（select_sim_case.py：工作量中位数；首轮完整交付固定 --paths all；--case 仅钉死仍触发目标 kernel 的真实 case）
4. 生成典型 case 驱动脚本（策略 A 窗口采集；必要时策略 B 缩小 + 强制复验；A/B 失败策略 C 缩分核维度阶梯驱动，先 4 核后 1 核）
5. 逐 kernel 采集（collect.sh 策略 A 窗口采集 --timeout 180 --meta ...）
6. 组装总清单（build_sim_index.py → sim_index.json）
7. 产出采集状态表 → 数据包交回调用方
```

0. **全 kernel dispatch执行路径枚举门禁（硬门禁）**：`scripts/dispatch_kernel_enumerate.py <impl.py>` 以 AST 枚举
   全部 `@triton.jit` 算子 kernel（排除 ZerosLike/Empty 等 framework 辅助 kernel）。**每个枚举到的 kernel 都必须出现在
   采集状态表中，禁止静默跳过。**

1. **环境准备**（SOC_VERSION、CANN 探测、simulator lib、Triton 编译开关）——见
   `references/msprof-simulator.md`「环境准备」。仿真阶段需
   `TRITON_DEBUG=1 / TRITON_ALWAYS_COMPILE=1 / TRITON_DISABLE_LINE_INFO=0`；
   探测阶段（步骤 2）无需 simulator lib（真实 NPU 执行）。

2. **真实 case 执行路径探测**（真实 NPU）。cwd=本轮目录 `roundsN/`（roundsN 轮次约定，
   输入/产物/日志自包含）：
   ```bash
   # rounds1（首轮）: 必须真实全量探测；矩阵内嵌 impl/task/同名 JSON + 器件 + CANN 指纹
   <skill>/scripts/dispatch_probe.py --impl <impl.py> --task <op.py> --output sim_dispatch_matrix.json
   # roundsN（N>1）且版本不变: 复用 rounds1 矩阵（指纹一致→复用并留痕;不一致→自动重探）
   <skill>/scripts/dispatch_probe.py --impl <impl.py> --task <op.py> --output sim_dispatch_matrix.json \
       --reuse-from ../rounds1/sim_dispatch_matrix.json
   ```

   **跨轮复用规则（指纹与完整性双门禁，自动执行）**：dispatch 由 shape/attr/代码路径决定，与数值
   无关——impl/task 代码、多 case 任务同名 JSON、器件/CANN 环境均不变，且旧矩阵已完整成功
   探测全部 case 时才可复用。因此 rounds1 必须真实全量探测；roundsN（N>1）传 `--reuse-from`
   指向 rounds1 矩阵：指纹一致且矩阵完整 → 直接复用（拷贝到本轮并留痕 `probe_reuse` 溯源块 +
   打印复用日志，跳过真实探测，省去最耗时的步骤 2）；同名 JSON 缺失/变化、指纹缺失/不一致、
   旧矩阵存在未探测或失败 case → 自动回落全新全量探测。指纹未知一律不复用，保守优先。

   逐 case 跑一次被测实现（`get_input_groups()`/`get_inputs()` 加载，seed(0) 可复现，
   与 verify/benchmark 同约定），用 `JITFunction.run` 钩子记录每次 kernel 发射
   （函数名 / grid / 入参 shape）→ **case × kernel dispatch 矩阵**（固化格式：cases 不含
   workload 字段；选择所需工作量由步骤 3 依 task 模块重算）。
   探测是后续一切的数据依据：典型 case 选择、策略 B 收缩、未触发判定都从这里来。
   **禁止跳过探测直接用 mini 几何冒充真实负载。**（--reuse-from 复用的是 round1 的
   真实探测结果，不属于此类违规。）

3. **典型 case 选择**（用户确认策略：**工作量中位数触发**）：

   ```bash
   <skill>/scripts/select_sim_case.py --matrix sim_dispatch_matrix.json --impl <impl.py> \
       --task <op.py> --output-dir <workdir>/simulator   # --paths all：每条路径一个典型 case
   #   [--paths k1,k2]   仅为既有全量状态表补建指定 kernel 驱动；不得用于首轮完整交付
   #                      （失败重采优先保留全量 selection，使用 collect_all.sh --only）
   #   [--case 12]       钉死 case（覆盖中位选择）
   #   [--kernels k1,...] kernel 全集（来自步骤 0 枚举；缺省取矩阵并集）
   #   [--cpu-construct] 构建期 randn 落 CPU（采集态下多 case 构建发射是固定大头，见关键认知 8）
   ```

   对每个 kernel：取其触发 case 集合按 `total_numel` 排序的**中位数** case（平局取序号小者；
   矩阵 cases 固化不含 workload，`total_numel` 由 select_sim_case.py 依 task 模块重算）；
   从未被任何 case 触发 → 状态表标「未触发」。显式 `--case N` 也必须实际触发目标 kernel，
   否则选择脚本报错，禁止生成 dispatch_path 属于其他 kernel 的 ready 驱动。

4. **生成典型 case 驱动脚本 + 仿真 shape 策略**：
   - **策略 A（默认）——窗口采集**：`sim_case__<kernel>.py` 原样加载真实典型 case 入参，
     `collect.sh` 的 `--timeout`（默认 180s）为采集窗口：到点由 collect.sh 对仿真进程发
     SIGINT 强杀、**保存已仿真部分**并继续 parse（机制：`KillBinaryProcess()` →
     "existing data has been saved for subsequent analysis"，本质是模拟 CTRL-C）。
     **零改码、真实语义**；只有 kernel 在窗口内跑完才交付完整数据。
     交付门槛 = **产物完整 + 执行完整**：**存在的**核侧各自的 instr/code CSV 非空（纯 V/C 算子另一侧记 absent，不算缺失）
+ trace.json + visualize_data.bin，
     且日志含独立 `DONE` 行。缺产物、缺 `DONE` 或窗口截断均 `verdict=fail` 转策略 B；
     **部分数据不交付**（部分仿真的 pipe 占比代表已仿真前段而非稳态，实测 5min 部分采得
     VECTOR 88% vs 全量 43min 得 SCALAR 75%，偏置数据不得流入诊断）。
   - **策略 B（策略 A 失败时）——保语义收缩 + 复验**：仿真工作量 ≈ **program 数 ×
     单 program 内循环迭代次数 × 单个迭代工作量**。**冻结单个迭代工作量**（dtype、head_dim、
     BLOCK 相关参数、≤128 的维度、group_size/feature_shape/mask 等路径决定 attr），只收缩
     program 数与迭代次数（>128 的大维度）。操作：
     1. 依据步骤 2 矩阵中该 case 的 grid / arg_shapes 证据，编写收缩规格
        `shrink_spec.json`（`{"<kernel>": {"case_idx": N, "overrides": [{"input": 0, "dim": 1, "value": 128}]}}`，
        input 为 forward 位置参数序号 0-based，dim 为张量轴；无 dim 键 = 整体替换联动 attr）
     2. `select_sim_case.py ... --shrink-spec shrink_spec.json [--kernel-shrink <k>]`
     3. **强制复验**：脚本对缩小几何重新探测，kernel 集合与各 kernel launch_count 必须
        与源 case 完全一致 → 采纳 `sim_case_shrunk__<kernel>.py`；否则自动回退真实 case
        并记 `shrunk_rejected`（禁止采纳改变语义的副本，禁止跳过复验）；以真实 case 为基准
        进入策略 C，不得从失败的 B 副本继续收缩或直接跳到 board/mini。
   - **spec 复用约定（跨轮对比性依据）**：`--shrink-spec` 缺省时，脚本只自动复用当前
     `output-dir`（本轮 `roundsN`）已有的 `shrink_spec.json`，**不会自动寻找上一轮**。
     跨轮复用必须显式执行 `cp ../rounds<N-1>/shrink_spec.json ./shrink_spec.json` 后再运行
     选择脚本。同一 spec 只是归因对比的必要条件；还须校验代码、任务、环境与仿真模式。
     `build_sim_index.py` 将结果写入 `sim_index.json.comparability`，适用范围见下文
     「跨轮对比：复现与优化收益」。
   - **策略 C（策略 A、B 均失败后的最终兜底 / 单核流水诊断）——缩分核维度的阶梯采集
     （先 4 核，不行归 1）**：
     用策略 B 同款 `shrink_spec.json` **只缩分核维度**（grid 来源张量轴：head/batch/
     q_chunk 等 → 4 或 1），shape 相应变小使 grid、host 预处理、配对前置 kernel 一并
     收缩；**迭代维度原样保留**（分核维度归 1 后恰好只剩 1 个核的完整 program 集）。
     核间独立 ⇒ 所采核的迭代链与全量跑时完全一致，稳态流水天然忠实。
     前提与红线（RFA 块稀疏 attention 实证，2026-11）：
     1. **wall-clock ≈ model RUN TIME（1:1，日志实测验证）**，model time ∝ 总活跃周期数
        ≈ program 数 × 迭代数 × 单迭代工作量。单 program 估算：
        `全量 model ms ÷ program 数 + 固定开销(编译+dwarf/addr2line 解析 1~2min)`。
        实测锚点：case26 全量 1272 program model 2.92e6 ms（wall 48min）→
        4 核 ~11-15min / 单核 ~2.3min model + 开销 ≈ 4min；小 shape 62s model ↔ 2min wall。
     2. **只缩分核维度，迭代维度不动**：稳态流水来自核内跨迭代相位重叠，迭代归 1 只能
        采到 fill/drain 序言尾音，WAIT/settle 归因失真。保留真实中位迭代数（≥16 摊薄
        fill/drain，优先取中位 case 原值，RFA 为 33 次 KV 迭代）。
     3. **一次 launch 须含该核完整配对 program 集**（如 cube+vector 两相程序）：孤立采
        单侧 kernel，等待事件永远不到达，stall 数据假真不分。
     4. **核间独立才成立**：先验核间不均衡 <5%（board 数据）时单核即全局代表；否则先
        按工作量分位选代表性核，并标注核间方差未覆盖。
     5. **边界效应**：首/尾迭代含 mask/折叠分支，指令构成偏置——归因时丢弃首尾各 1
        迭代统计。
     6. **走策略 B 同款强制复验**：`select_sim_case.py --shrink-spec` 对缩小几何重新
        探测，kernel 集合与各 kernel launch_count 必须与源 case 完全一致 → 采纳
        `sim_case_shrunk__<k>.py`；否则 `shrunk_rejected` 回退（分核维度收缩不改变
        per-核语义，但收缩写错轴会改变 kernel 集合，复验不可省）。
     操作（两档阶梯，先 4 后 1）：
     - **C-1 四核采集（首选）**：`shrink_spec.json` 分核维度 → 4（如 head 维 24→4），
       复验通过后 `collect.sh --case sim_case_shrunk__<k>.py --kernel <k> --timeout 0`
       全量跑（case26 ≈ 11~15min wall）；换来跨核样本——可顺带验证「核间不均衡 <5%」
       先验；交付标注 `cores=4`。
     - **C-2 单核采集（C-1 超时/预算不足的降级档）**：分核维度 → 1，其余同上
       （case26 ≈ 4min wall）；交付标注 `cores=1`。
     - 两档均：`--timeout 0` 表示不设部分采集窗口、等待自然完成；默认 1200s 整体上限 + 120s 保存余量（STRATEGY_C_CAP_SEC / STRATEGY_C_GRACE_SEC 可调），超上限强杀 app/msprof 进程组并记 `hard_cap_hit=true`、`verdict=fail`，不得交付。shrink_spec_hash 进
       `sim_index.json`，与策略 B shrunk 数据同链可比（spec 复用且其他必需指纹均一致时 comparable=true）；
       两档仍失败才进入显式降级，按下文「降级与交付边界」记录。
     **数据定位**：标注 `cores=N` + 收缩规格；只做相对 pipe 占比 / 逐指令周期 / 流水
     时间线归因，不做 board 绝对周期对拍。

5. **逐 kernel 采集**（一键驱动，支持多 kernel 并行）：

   ```bash
   cd <workdir>/simulator/roundsN
   # 单 kernel（策略 A 窗口采集）；tag 自动推导为 roundN
   <skill>/scripts/collect.sh --case sim_case__<kernel>.py --kernel <kernel_name> \
       --timeout 180 --meta <关联元数据.json>
   # 多 kernel 并行（推荐：从选择记录自动选驱动/meta，untriggered 自动跳过）
   <skill>/scripts/collect_all.sh --selection sim_selection.json --workdir . --timeout 180 \
       --jobs 4 [--only k1,k2]
   ```

   判读两态前，采集器对每个枚举 kernel 分别执行一次 `msprof op simulator`；底层过滤参数固定为
   `--kernel-name=<源码函数名子串> --launch-count=1`（由 `collect.sh --kernel` 默认封装）。
   首轮完整交付必须逐个覆盖全部已触发 kernel，不能用 `select_sim_case.py --paths` 取代采集。

   判读两态（成功与失败都写入 `<out>/capture_status.json`，由 `build_sim_index.py` 透传为
   `sim_index.json` 的 `capture` 字段）：**complete** = 存在的核侧各自 instr/code CSV 非空（absent 侧不算缺失）
+ trace.json +
   visualize_data.bin（`artifacts_complete=true`），且日志含独立 `DONE` 行
   （`execution_complete=true`）；**fail** = 缺产物（`artifacts_incomplete`）、窗口截断
   （`partial_capture`）或缺 `DONE`（`missing_done`）→ 转策略 B；B 亦失败 → 策略 C
   单核驱动 `--timeout 0` 全量采集。四类文件齐全但执行不完整同样 fail，部分数据不交付。
   `--meta` 传入该 kernel 的关联元数据（典型 case_idx、workload、dispatch_path、
   仿真模式——从 `sim_selection.json` 摘出），成功与失败均自动拷贝为
   `<out>/collection_meta.json`。失败必须标注（采集失败附日志摘要 / 未触发），禁止静默跳过。
   并行模式各实例产物目录天然隔离（`<tag>__<kernel>/`），失败粒度为单 kernel 可单独重采；
   并发度建议 `--jobs ≤ nproc/24`（每个 simulator 实例约占 24 个仿真线程 + 数 GB 内存）。

6. **组装总清单**：

   ```bash
   <skill>/scripts/build_sim_index.py --workdir <workdir>/simulator/roundsN [--soc $SOC_VERSION]
   ```

   聚合矩阵 + 选择记录 + collection_meta + capture + 四类产物判据 →
   `sim_index.json`（按 tag 分轮，幂等可重跑）。只有 `capture.verdict=complete`、
   `artifacts_complete=true`、`execution_complete=true` 且磁盘存在的核侧各自 instr/code CSV、trace、
   visualize_data 都非空时才标记 `status=collected`。**清单即交付物**：每条记录包含真实
   workload、dispatch_path、仿真模式与复验结论、shrink_spec_hash，以及 OPPROF 目录、日志、
   四类产物和 capture_status 的 POSIX 相对路径；每轮带 `env` 环境指纹
   （impl_sha256 / task_sha256 / task_json_sha256 / cann_version）与 SOC；`cann_version` 由
`scripts/cann_env.py` 唯一实现（取真实路径目录名，软链 `.../latest/cann` 会解析到实际安装），
`collect.sh` / `dispatch_probe.py` / `build_sim_index.py` 三处必须同值，否则会出现同环境被判不可比；
≥2 轮时自动生成 `comparability`
   跨轮对比性校验（指纹或 spec 不一致 → `comparable=false` 并列明原因）。
   缺 workload↔产物映射的采集视为未交付；**跨轮归因对比前必须先校验 comparability**。
   **路径与轮号约定（机器可校验）**：`sim_index.json` 中所有产物路径一律记为**相对本轮
   目录的 POSIX 路径**（正斜杠，禁止绝对路径/反斜杠）；每轮 `tag` 必须是 `roundN`，且与
   目录 `roundsN`、产物目录 `roundN__<kernel>/`、日志 `log/roundN__*.log`、清单分节
   `rounds.roundN` 完全一致，不一致即视为不可追溯、不得交付。

7. **产出采集状态表**（每个枚举到的 kernel 一行）：

   ```
   | kernel_name | 典型 case_idx | workload(shape/batch/seq_len/dtype) | dispatch_path | 是否采集(✓/失败/未触发) | 仿真模式(real/shrunk) | 备注 |
   ```

   每行均有状态只代表覆盖情况已登记；存在失败或降级时不得宣称完整 simulator 采集成功。
   **数据包必含五项**（缺一即未交付）：① `sim_dispatch_matrix.json`（case×kernel 执行
   路径矩阵）② `sim_selection.json`（典型 case 选择与 shrunk 复验结论）③ 每 kernel 的
   `roundN__<kernel>/` 产物目录 ④ `log/roundN__<kernel>.log` 采集日志 ⑤ `sim_index.json`
   总清单；另附本采集状态表。
   交付检查：枚举 kernel 无缺行；每条 collected collection 的 workload、dispatch_path、
   仿真模式、OPPROF 目录、日志、双侧 instr/code CSV、trace、visualize_data 与
   `capture_status` 相对路径齐备，且通过步骤 5 的完整性判据。
   交付后继续执行本 skill 的 `profiling.py archive import-simulator` 整轮交接；
   不能只口头传路径或逐 kernel 拷贝，失败/降级记录不能冒充 collected。

### 降级与交付边界

有真实 task/cases 时按 **A → B → C（先 4 后 1）→ 显式降级** 执行，策略细节以步骤 4 为准。
无真实 task/cases 时允许直接使用 mini；除此之外，mini 只允许在 A/B/C 均失败后使用。

- **board**：`msprof op` 在真实 NPU 上采集，**通常秒级完成**（相对 simulator 的分钟到小时级），
  保留真实 workload，提供 kernel 时间和 pipe 概览，无逐指令 CSV/完整仿真 trace；
  不得代替 simulator 数据包交接。
- **mini**：显著标注「非真实 case」，记录实际构造的 workload，仅作探索；不能声称真实
  case 路径已覆盖，不能用于真实 workload 的性能收益结论。
- 两类降级都必须在**采集状态表**备注原因、降级方式、实际 workload、产物位置和缺失能力；
  原 simulator 行保留失败状态。降级结果单独标识，不得伪造 simulator 的 complete/collected。

### 跨轮对比：复现与优化收益

`sim_index.json.comparability` 是**同版本仿真归因对比**的检查结果，不是优化收益判定器：

- **同版本复现/归因对比**：impl、task、多 case 同名 JSON、SOC、CANN、仿真模式与
  shrink_spec_hash 必须一致且有效；缺失/unknown 或不一致时不得直接对拍 pipe/trace。
  `real` 模式无收缩 spec 合法；`shrunk` 必须有同一 spec。相同 spec 本身不保证可比。
- **优化前后收益比较**：允许 impl 不同，但须分别采集并记录两轮 impl 指纹；保持真实
  workload/case、任务定义、环境和测量方式一致，比较真实执行的 wall time 或同口径绝对周期。
  不得把 simulator 宿主仿真耗时当作 kernel 延时，也不得将缩小负载的周期外推为真实收益。
  两版各自用同指纹证据归因；impl 变化导致的 `comparable=false` 保留，不改写为 true。
  其他差异或证据缺失必须先解决，不能仅凭归一化 pipe 占比差宣称加速。

## 产物布局约定（固化：全部 simulator 产物下沉一级到 `<workdir>/simulator/`）

算子工作目录（`<workdir>`）下**所有** simulator 产物统一放入 `simulator/` 子目录，
与算子本体文件（任务 .py/.json、output/、report.md 等）隔离。

**轮次版本化（roundsN 约定，强制）**：同一版本算子的第 N 次 profiling 采集，
其**全部**输入/产物/日志整体存放在 `simulator/roundsN/` 下，轮与轮之间完全隔离、
互不覆盖。第 N 轮的 tag 约定为 `roundN`（产物目录 `roundN__<kernel>/`、日志
`log/roundN__*.log`、清单 `rounds.roundN` 分节，三者同名可追溯）。禁止多轮共享
根层的 matrix/selection/驱动/meta——后轮覆盖前轮输入会导致 `sim_index.json` 轮次
记录引用错版中间态（meta 滞后误标仿真模式、comparability 误判），且被覆盖轮次的
输入永久不可追溯。

```
<workdir>/
└── simulator/                        # ★ simulator 产物根
    ├── rounds1/                      # ★ 第 1 次采集的一切（自包含）
    │   ├── round1__<kernel>/         #   msprof 产物（OPPROF_* + collection_meta + capture_status）
    │   ├── log/                      #   round1__<kernel>.log / .log.watchdog / stale__* 归档
    │   ├── sim_dispatch_matrix.json  #   本轮探测矩阵
    │   ├── sim_selection.json        #   本轮选择记录（含 shrunk 复验结论）
    │   ├── shrink_spec.json          #   本轮收缩规格（策略 B；跨轮复用须显式拷贝）
    │   ├── sim_case__<k>.py          #   本轮驱动（策略 A 真实 case 原样）
    │   ├── sim_case_shrunk__<k>.py   #   本轮缩小副本驱动（策略 B，复验通过才使用）
    │   ├── meta__<k>.json            #   本轮采集关联元数据（采集前依本轮 selection 生成）
    │   ├── round_meta.json           #   轮级备注（可选：降级/异常/输入不可追溯说明）
    │   └── sim_index.json            #   本轮自包含清单（rounds.roundN 分节）
    ├── rounds2/ ... roundsN/         # 第 2..N 次采集（结构同上）
    └── sim_index.json                # 顶层合并清单：rounds.round1/round2/... + 跨轮 comparability
```

各步骤在 roundsN 约定下的落点（`R=<workdir>/simulator/roundsN`）：

```bash
mkdir -p $R && cd $R
# 步骤 2 探测 → 本轮目录
dispatch_probe.py  --impl ... --task ... --output sim_dispatch_matrix.json
# 步骤 3/4 选择+驱动+meta → 本轮目录（策略 B 加 --shrink-spec shrink_spec.json）
select_sim_case.py --matrix sim_dispatch_matrix.json --impl ... --task ... --output-dir .
# 步骤 5 采集（tag 缺省自动推导 roundN）
collect.sh --case sim_case_shrunk__<k>.py --kernel <k> --meta meta__<k>.json
# 步骤 6 清单（本轮自包含 + 顶层合并）
build_sim_index.py --workdir . --matrix sim_dispatch_matrix.json --selection sim_selection.json
build_sim_index.py --workdir . --matrix sim_dispatch_matrix.json --selection sim_selection.json \
    --output <workdir>/simulator/sim_index.json   # 逐轮合并，rounds.roundN 分节追加
```

- **轮号推导**：新轮 N = 既有 `rounds*` 目录最大编号 + 1；轮目录一经落盘不得复用/覆盖。
- **spec 复用不等于可比**：重采时显式拷贝上一轮 `shrink_spec.json` 到本轮目录；还须
  通过「跨轮对比：复现与优化收益」中的全部检查，才能做同版本归因对比。
- **meta 时效（硬性）**：`meta__<k>.json` 必须在采集前依**本轮** `sim_selection.json`
  生成（含 active_driver / shrunk_spec_hash），禁止跨轮复用旧 meta——否则 shrunk 轮会被
  误标 real、comparability 误判为可比。
- **重采防护（硬性）**：采集器在 msprof 启动前必须把 `<tag>__<kernel>/` 内历史
  `OPPROF_*` 归档移出 find 作用域（如 `log/stale__*`）；verdict 只允许指向本轮新目录。
- 顶层合并清单按 tag 追加（`rounds.roundN`），跨轮归因对比前先校验 `comparability`；
  本轮自包含清单用于单轮交付与追溯。
- **Profiling 交接（硬性）**：运行 `profiling.py archive import-simulator <workdir>
  output/opt_iter_N --round roundN`，整轮进入该迭代的 `profiling/collections/simulator/**roundsN**`
  （轮号展开为 `rounds{N}`，是 `rounds1` 不是 `round1`）；
  默认相对软链，需自包含时加 `--copy`。交接 import 与下游 `archive check`（归档自检）都会
  校验 **`sim_index` 本身**（格式/轮号分节/路径边界/artifacts 相对路径）、capture 与双侧产物、
  日志、非 partial、路径和 impl SHA-256；**任一校验失败即中止交接、不得登记 manifest**，
  禁止逐 kernel 搬运或绕开清单。
- 历史遗留的共享单例布局目录（matrix/selection 等在 simulator 根层）视为 legacy：迁移到
  roundsN 时按产物目录/日志前缀归位；输入已被覆盖不可追溯的轮次在 `round_meta.json`
  中标注，仅保留产物。legacy 数据须按新判据重建 sim_index 后才可交接。
- 数据包完整性判据：Cube + Vector 核各自两张非空 CSV、`trace.json`、
  `visualize_data.bin` 和含独立 `DONE` 行的采集日志均齐备；capture 同时满足
  `verdict=complete`、`artifacts_complete=true`、`execution_complete=true`；
  `sim_index.json` 每条 collected collection 的 workload 映射与相对路径齐备。
  `capture_status.json` 记录本次采集实际使用的仿真目标 `soc_version`（按 `platform_config`
  规范化的芯片名，如 `Ascend950DT_9582`；环境变量给小写别名时会被规范化并在告警中说明），
  供报告与跨轮对比标注仿真目标。
  `capture_status.json` 与 `artifacts.per_side_csv` 均逐侧记录 cube/vector 的
  instr_csv、code_csv 和 complete；任一侧 false、缺路径或磁盘文件为空均不得 collected。
  达到采集硬上限（`hard_cap_hit=true`）即使其他字段看似完整也一律 fail。

## 采集层产物口径（C0–C3）

**第一步永远是上板 msprof 秒级采集**：先对该 case 采集上板数据（`msprof op`，秒级），
再据 `task_duration_us` 选 kernel。C0 的排序依据来自 C1 的上板输出，因此顺序是
「先上板采集（C1）→ 再定分析对象（C0）」；下框按产物编号排列，不代表执行先后。

```
C0  分析对象确定（profiling.py collect target）
        case ← simulator 典型 case（工作量中位数）
        kernel ← 该 case 上板采集 → task_duration_us 降序 top-1；
                 kernel_verdicts.json 登记 exhausted 的顺延
        → analysis_target.json（选择依据，主报告 §1 唯一数据源）
C1  上板采集（msprof op）→ profiling.py collect board → board.json
        → profiling.py collect side-issues → side_issues.json（附带问题判定：负载不均衡/
        Bank 冲突/L2 低命中/活跃核不足/降频，阈值内置可调，命中进主报告 §3
        附带问题区块——展示项，不构成归因依据）
        总表 pipe 占比区块的数据源；framework 辅助 kernel 单独归因，不混入
C2  IR 采集（强制，无条件，与本轮代码同指纹）
        ① run_and_extract.sh 采 ttir / ttadapter / last_pass.mlir 及实际编译输入；
        ② profiling.py collect ir-replay 对同一输入补采 multibuffer 全量 dump 与 pass diff，
           状态统一落 ir_replay.json，任何失败必须带退出码与原因——
        IR 是三个维度的共同现货：SCALAR 形态归类 / 双流水查表取证 /
        sketch traffic 的同指纹 TTIR 输入；禁止等用到时才采（彼时大概率凑不齐
        同指纹代码状态），也禁止复用历史 IR 快照
C3  仿真采集（本 skill 采集层产出 trace.json，作为分析层 A1/A2 的输入）
        pipe 占比须来自未截断的完整执行：策略 A 只有在窗口内自然完成并打印独立
        DONE 行时才可交付；策略 C 缩分核采集同样须满足产物完整 + 执行完整。
        跨轮对比必须同采集策略（同 timeout / 同收缩规格）才可比；缩分核占比
        只作相对归因，禁止外推绝对延时；同一代码指纹（md5）下优先复用既有
        完整仿真产物，禁止重采。
        采集后执行 profiling.py archive import-simulator 整轮交接，分析层只从
        profiling/collections/simulator/roundsN/sim_index.json 定位 trace。
        只消费 status=collected，且 capture.verdict=complete、artifacts_complete=true、
        execution_complete=true 的数据包；failed/pending/空轮不得交接，缺 DONE、
        窗口截断及其他部分仿真数据均不得流入诊断。
```

## 分析层（A1–A5，消费采集产物，数据全部脚本产 JSON）

### trace 六项硬口径（A1/A2 必读）

1. **结构识别**：子核 trace 用 metadata `process_name` 建 pid→pipe；合并文件按 `pid=coreN.*` + `tid=pipe` 识别，不能笼统把两者都当成 tid。
2. **活跃区间**：筛 `ph=X`，剔除 WAIT_FLAG/BAR 后取 eff 并归并；queue 与 active/eff 不得混算。
3. **重叠指标分别判定**：普通 pipe 对 = 交集/min(活跃A,活跃B)，<10% 命中适用 pipe 对的掩盖失效；`cv_union.overlap_pct` = C/V 有效工作区间交集/并集，仅作整体重叠描述，不判定跨核流水生效。侧内双流水 ≥30% 判据仅作用于 C 侧 `max(C_MTE1_MAC,C_MTE2_MAC)` 和 V 侧 `V_MTE2_VEC`，不作用于 `cv_union`；具体定义见下述参考资料。
4. **等待归因**：子核读 WAIT_FLAG detail 的 PIPE/TRIGGERPIPE/FLAGID；合并 trace 的 SET/WAIT 可表现为 B/E 与 flow 事件，须按对应形态解析，不能只按 pid 猜。
5. **pipe 数量**：18 仅是相应 1C+2V 基础形态；实际 pipe 清单必须由 metadata 动态发现，禁止硬编码或凑数。
6. **详情入口**：以上细则以 `references/simulator-bubble-analysis.md` 为准；执行 A1/A2 或回答 trace 方法问题前必须阅读。
7. **单维达成 ≠ 整体收敛**：任一 pipe 对达到 ≥30% 只说明该维度达成，不得据此宣称 converged/exhausted；整体收敛仍须稳态 busy ≥95% + C 掩盖 + V 掩盖 + 无★阻塞四项同时成立，并说明其余维度与阻塞证据。跨核是否流水须另查迭代级执行区间与 SET/WAIT 依赖，不能用一个整体重叠百分比代替。

```
A1  仿真口径 pipe 占比 + bound_pipe 判定（profiling.py trace analyze ratio 板块，强制）
        瓶颈归因（"卡在哪个 pipe"/bound_pipe）一律以本步仿真口径 JSON 为准：
        每 pipe 活跃区间占比（queue/active 双口径）+ 分侧并集 + bound_pipe。
        A5 上 VECTOR = 实际发现的寄存器 pipe（RVEC* 等）区间**并集**（禁止按
        pipe 相加）；VRF*/VREG* 未证实、非必需。归并明细落
        pipe_merge.merged_raw_pipes 随 JSON 输出。
        上板总表 pipe 占比（C1）仅供参考，与本步结论冲突时以本步为准。
        无仿真产物（C3 未走通）时本步显式失败块，bound_pipe 禁止由上板
        占比替代推断。
A2  空泡维度（子报告 A）：
     profiling.py trace analyze 一次读入 trace、一次分组归一化，四板块共享同一解析
     结果、落一份 trace_analysis.json：
     busy 板块（仅 busy 闸，--gate 时未达 rc=3）→ overlap 板块（A5 寄存器
     pipe 归并 + C/V 掩盖矩阵 + CV 并集重叠）→ bubble_gap 板块（bound 候选
     空泡 ∩ 他 pipe 活跃 → 缺失掩盖对 + 存储层级 + arch 首查提示）→
     compiler-options.md 查表（A3/A5 差异附录：先核对 multibuffer_mode 实际
     下发值，默认形态不成立 ≠ 编译器异常）→ IR 取证（ir_loc_resolver /
     dual_buffer_vars / last_pass_inventory / profiling.py ir diff-pass）→
     卡点归因：代码侧可修 → 建议；编译器侧证据充分 → 不可实现项
     （《编译器需求单》：卡点 + 期望行为 + 证据），状态记 blocked/未收敛停止。
     收敛定义（不变）：busy ≥95% + C 掩盖达成 + V 掩盖达成 + 无★阻塞点，
     四项同时成立才记 converged；blocked 不属于收敛，也不满足 exhausted 豁免。
A3  草图冗余（子报告 B 一至三节）：
     **流程唯一来源 = references/sketch-redundancy-flow.md**（执行 A3 前必读）。
     hints.json 提供 semantic_read_mb / semantic_write_mb；有草图时先执行
     profiling.py sketch model 校验表达式、任务下限与代码指纹，再执行
     profiling.py sketch traffic --mlir <同指纹TTIR> --symbols <循环界> --hints <hints>。
     脚本直接比较 IR 逻辑搬运量与语义必需量：相等=无冗余；更大=存在冗余并定位
     变量/循环/源码站点；更小=口径异常；缺语义量、缺符号、未解析或条件站点=待确认。
     不做 trace/CSV 通道对账。条件站点仅给执行上界；循环次数不单独证明同址重复
     或硬件事务放大。rc=0 包括无冗余与存在冗余，rc=3 表示待确认或口径异常。
     建议表行准入 = 存在冗余 + 变量级可去除性判断；失败时保留标题和具名失败块。
A4  峰值缺口（子报告 B 第四节）：
     profiling.py collect chip-spec（本机规格分母）× kernel_sketch.json 语义量（profiling.py sketch peak-gap
     机械求值）→ 逐 pipe 对拍；缺口 >10% 归因七类，≤10% 判达峰。
     实测速率来源优先级：--measured-rate 显式 > board.json aiv_active_bw >
     resource_audit MFU（profiling.py sketch audit 消费同指纹 CSV，--audit-json 接入）。
     CSV 审计仅提供 A4 忙时每核实测速率，不参与 A3 冗余判定或通道闭合。
     `--audit-json` 只在 kernel、case 与当前目标一致，且 audit 代码指纹与 sketch /
     `--expect-md5` 匹配时消费；缺身份、跨 case 或过期审计保持 null + reason，禁止取值。
     所有速率统一为 busy 窗口每核口径，缺口只比较每核理论/实测；理论时间另用
     kernel 总量÷全芯片聚合速率，禁止跨粒度对拍。缺同粒度实测时保持 null，不判定。
     **本维度只归因忙时效率**（pipe 活跃窗口内为何没跑满）：搬运 pipe 首查单次
     作业块大小（效率随块大小单调上升，descriptor 固定开销主导）；VECTOR pipe
     首查单次发射计算量（小 tile 逐元素操作 → 发射密度低）；排除项须注明 shape
     依赖（L2 命中率类结论不可跨 shape 外推）。空泡/占用类根因不写入本维度
     （归子报告 A）。MTE2/MTE3 分 C/V 侧行 + HBM 共享封顶合并行
     （min(各 hbm_shared 侧聚合)，不分侧叠加）。
A5  SCALAR 触发：上板 SCALAR 占比 >30% → profiling.py ir locate 标量降级形态归类
     + 热行定位，根因按性质并入子报告 A（等待链形态）或 B（计算效率形态）
```

## 收口：根因 → 重采 → 报告归档

主报告总表除流水线占比与三维度结论外，**必须含「建议优化方向」列**（每 kernel 一行，格式 = 方向描述 + 主编号 + 依据章节，落到变量级 / 源文件:行）。编号按
`references/optimization-point-map.md` 由症状映射得到，**引用** `triton-latency-optimizer/references/Index.md`
的既有编号（不新增、不重排、不维护第二套目录）；证据不足时写「待确认（缺 … 证据）」且不填编号，不得空列。

- **根因与建议**：全部根因落到变量级 / 源文件:行 + 证据；建议按优先级排序
  （空泡类优先），仅可实现项进建议表；不可实现项进子报告 A「三、不可实现项」。
- **失效与重采**：任一 kernel 代码改动（md5 指纹变更）→ 上板 CSV / 仿真 / IR
  全部重采，禁止复用历史快照；跨轮数据可比性以指纹为准。
- **输出报告（一主两子）+ 归档自检（profiling.py archive check）**：报告结构、总表规则、
  报告纪律见 `references/report-templates.md`（唯一模板来源）。

## 脚本契约（JSON 中间层，强制）

- 每个采集/分析脚本只产 JSON；**报告是 agent 唯一手工环节，报告中的每个数字必须可溯源到 JSON 字段，禁止转录计算**；
- 数据缺口在 JSON 中显式 null + reason，禁止估算填充；
- 采集/分析失败：对应报告节**保留标题 + 失败块**（失败阶段 / 退出码 / stderr 摘要 / 已试策略 / 重采建议），禁止删节；§5 按证据等级降级给建议（实测 > 上板 > 静态 IR > 架构推断，逐条标注）。

| JSON 产物 | 产出脚本 | 消费方 |
|---|---|---|
| `analysis_target.json` | profiling.py collect target（C0） | 主报告 §1 |
| `board.json` | profiling.py collect board（C1，msprof CSV） | 总表占比 / task_duration_us kernel 排序 |
| `side_issues.json` | profiling.py collect side-issues（C1） | 主报告 §3 附带问题区块 |
| `trace_analysis.json` | profiling.py trace analyze（A1+A2，仿真 trace 一次解析落一盘） | **ratio 板块 = bound_pipe / 每 pipe 活跃占比（瓶颈归因唯一数据口）**；busy 板块 → 子报告 A §一；overlap / bubble_gap 板块 → 子报告 A §一/§二 |
| `kernel_sketch.json` / `variable_traffic.json` | profiling.py sketch model / sketch traffic（A3） | 子报告 B §一至三 |
| `resource_audit.json` | profiling.py sketch audit（A4，同指纹 CSV） | A4 忙时每核实测速率 |
| `peak_gap.json` | profiling.py sketch peak-gap（A4） | 子报告 B §四 |
| `ir_locate.json` | profiling.py ir locate --json（A5） | SCALAR 触发归因 |

trace 口径唯一内核：`scripts/trace_ops.py`（区间归并 / 稳态窗口 / 分侧并集 /
A5 pipe 归一化 / bound 候选 / 掩盖对清单与重叠度）；统一入口：`scripts/profiling.py trace analyze`
（一次读入 trace、一次分组归一化，ratio/busy/overlap/bubble_gap 四板块共享同一解析结果，
落一份 trace_analysis.json）。**口径修改只改 trace_core，禁止在任一脚本内私改**。

草图表达式白名单求值唯一来源：`scripts/sketch_ops.py`（AST 口径：数字 /
符号 / 四则 / // / 一元负号 / cdiv，其余拒绝）——pipe_time_model /
peak_gap_table 共用，禁止再写 regex+eval 变体。

## kernel_verdicts.json（跨轮登记表，工作目录顶层）

agent 在每轮报告结论后更新，C0 脚本只读：

```json
{"<kernel>": {"status": "exhausted|optimizable|pending", "evidence": "...",
              "round": "opt_iter_N", "code_md5": "..."}}
```

`exhausted` 登记条件（三项同时满足，证据缺一不可）：双流水已收敛（busy ≥95% + C/V 掩盖 + 无★阻塞点）+ 峰值缺口 ≤10% + 冗余清单无可实现去除项。只有 verdict 的 `code_md5` 与本轮当前代码一致时，status=exhausted 才允许 C0 顺延；指纹缺失或不同必须重新分析。

## 归档（§5.1，skill 自包含）

新归档首选 `opt_iter_N`，`iter_N` 仅用于兼容既有产物；两种命名不得在同一轮混用。

```
<workdir>/
├── kernel_verdicts.json              # 跨轮登记表，只在工作目录顶层
└── output/opt_iter_N/
    ├── code.py / optimized_code.py   # 本轮代码（含指纹）
    ├── verify/verify_result.json
    ├── verify/perf_result.json
    ├── log.md
    ├── manifest.json                 # 机读指纹链 + profiling_reports + collections
    └── profiling/
        ├── final_report.md           # 主报告（kind=main，七节固定）
        ├── dual_pipeline_report.md   # 子报告 A（kind=dual_pipeline）
        ├── sketch_analysis_report.md # 子报告 B（kind=sketch_analysis）
        └── collections/
            ├── <board采集名>/        # 上板原始采集，只增不删
            └── simulator/roundsN/    # Simulator 整轮交接；含 sim_index.json
```

Simulator 采集完成后执行机械交接，不逐 kernel 复制、不手工改写路径：

```bash
python3 <skill_dir>/scripts/profiling.py archive import-simulator \
    <workdir> output/opt_iter_N --round roundN          # 默认相对软链
# 需要可脱离 simulator/ 源目录移动的归档时显式加 --copy
```

`import-simulator` 自身即做校验，任一不过即中止且**不登记 manifest**：迭代目录落在
`<workdir>/output/` 内、`sim_index` 与磁盘 capture 的完整性、非 partial、impl SHA-256；
软链模式下还校验**软链目标存在且不越出 workdir 边界**（悬空链/越界链一律拒绝登记）。
`archive check <workdir>` 是交接后的独立复检（格式/轮号分节/artifacts 相对路径/软链目标/
路径边界/报告 kind 与 code_state_md5），二者都要通过才算交接完成。

源固定为 `<workdir>/simulator/roundsN`，目标固定为上述 `collections/simulator/roundsN`。
**落点映射（硬性，易错）**：`--round roundN` 中的轮号会展开为 `rounds{N}`，因此
`--round round1` → `profiling/collections/simulator/**rounds1**`（带 s），**不是** `round1`；
源目录、目标目录、`sim_index.json` 分节三处同轮号必须一致。
**校验失败不得交接（硬性）**：交接 import 与 `archive check`（归档自检）都会校验
**`sim_index` 本身**（格式、轮号分节、路径边界、每条的 artifacts 相对路径）、产物与执行
完整性、非 partial、软链目标、`impl_sha256` 与 `code_state_md5`；任一校验不通过时，import
必须中止且不得登记 manifest，不得“先登记后修”。
`manifest.collections[]` 对应条目固定记录 `kind=simulator` / `round` / `path` / `source_path` /
`sim_index` / `link_mode=link|copy` / `impl_sha256` / `code_state_md5`。重复执行幂等，保留其他
采集条目；目标已存在但未登记、link/copy 模式冲突或指纹不一致时禁止自动覆盖。copy 归档可
脱离源目录自检，link 归档要求源目录和软链持续有效。

manifest 每轮必填：`iter` / `code{file,md5}` / `verify` / `benchmark` / `geomean` / `verdict` /
`profiling_flow` / `analysis_target`（case+kernel+analysis_target.json 路径）/
`profiling_reports[]`（file + kind + code_state_md5）/ `collections[]`。无本轮 profiling 时
`profiling_flow: false`。

流程末尾运行 `python3 <skill_dir>/scripts/profiling.py archive check <工作目录>`：除指纹链、
三份报告固定节、总表免责标注和报告登记外，还强校验 Simulator 轮目录与 tag、清单路径边界、
软链目标、采集状态、双侧 per_side_csv、四类非空产物和代码 SHA-256，并分别对 sim_index 与磁盘 capture_status
核验 `verdict=complete`、`artifacts_complete=true`、`execution_complete=true` 及非 partial。
存在 failed/pending、缺 DONE、窗口截断、达到硬上限、空轮或断裂软链均 FAIL；FAIL 时明确标注
「归档未通过」。旧格式仅接受明确 `mode=full` 且非 partial 的 complete 记录。

## 关键行为认知

1. **整应用都被仿真，不止 `--kernel-name` 指定的 kernel**：驱动脚本只跑目标典型 case 的
   单次 forward（无 warmup）——case 大小决定仿真时长，这正是策略 A/B/C 存在的原因。
2. **子进程退出码非 0 ≠ 采集失败**：最终必须同时满足 `capture.verdict=complete`、
   `artifacts_complete=true`、`execution_complete=true`，且磁盘存在的核侧各自 instr/code CSV、trace、
   visualize_data 均非空（`collect.sh` 内置），不能只看退出码、DONE 或四类文件中的任一项。
3. **大 shape + `atomic_add` 会卡死**：窗口采集（默认）对卡死天然免疫——窗口到点
   由 collect.sh 对 app 进程发 SIGINT 强杀并保存已仿真部分；无论四类产物是否落盘，
   未打印 DONE 的截断都 fail 并转策略 B 收缩复验；A、B 均失败转策略 C，先 4 核后 1 核，
   `--timeout 0` 全量跑。仍失败按「降级与交付边界」处理，不得默不作声换负载。
   ⚠️ 窗口触发用外部 SIGINT 而非 msprof 内置 `--timeout`——实测内置 timeout 不按设定生效
   （设 180s，模型实跑 547s 直到外层击杀）。
4. **部分数据不交付**：部分仿真的 pipe 占比代表已仿真前段，非稳态（实测 5min VECTOR 88%
   vs 全量 SCALAR 75%）。因此判读门槛为产物完整 + 执行完整：四类产物缺一不可，且日志
   必须含独立 DONE 行；缺产物、缺 DONE 或窗口截断均 fail 转策略 B（保语义收缩 +
   复验拿完整无偏数据），偏置占比不得流入诊断。
   **占比高 ≠ 瓶颈类型**：某个 pipe 占比高只说明该单元忙，不能直接推出访存/计算瓶颈；
   访存归因必须结合 MTE2/MTE3 等访存 pipe 的占比、活跃区间与等待证据，采集侧不下结论。
5. **探测与仿真使用同一约定**（seed(0)、`get_input_groups()` 顺序、1-based case 序号），
   保证探测到的路径与 verify/benchmark 观测一致；数值不影响 dispatch（dispatch 由
   shape/attr 决定），因此策略 B 重建张量值是安全的——但形状/attr 改动必须复验。
6. **Cube + Vector 核数据都要采到**：缺任一侧的数据包对诊断方不完整，须标注。
7. **多 kernel 可并行采集**：各 kernel 的 msprof 实例相互独立（仿真进程、产物目录隔离），
   并行不改变语义与产物布局；并发度受主机 CPU/内存约束（每实例约 24 仿真线程 + 数 GB
   内存），`collect_all.sh --jobs` 控制，失败以单 kernel 粒度重采。
8. **采集成本的计算单位是"发射次数"而非"工作量"——`--cpu-construct` 的由来**：采集态下
   每次 kernel launch 都带逐指令统计开销（实测放大约百倍），而选 case 写法
   `get_input_groups()[CASE_IDX-1]` 须先**全量构建所有 case**（Python 语义：取下标前
   函数必须执行完），多 case 任务的构建期 randn 发射会吃满采集窗口，且**策略 B 的 spec
   只缩选中 case 的 forward 工作量、缩不到构建期发射**。对策：`select_sim_case.py
   --cpu-construct` 生成构建期 randn 落 CPU 的驱动（仅选中 case 上 NPU，进 forward 前
   还原拦截）——数值可安全重建（认知 5 同一契约），复验门禁不变。判别：裸跑驱动
   （不经 msprof）秒级 DONE 而采集态超时 → 即此症（实测 20 case 构建裸跑 2.6s、采集态
   720s 未完成；加 `--cpu-construct` 后数分钟 complete）。
9. **采集窗口默认统计整个应用墙钟**（import/构建/编译/仿真全在窗口内），并非只有 kernel
   仿真。多 case/大构建任务可用两项驱动改造把窗口全部留给 kernel 仿真（2026-10-21
   RainFusionAttention 实测落地）：①**单 case 构建接口** `get_input_case(idx)`——task 文件
   加法式新增（前提：每 case 独立播种 SEED0+下标，与全量构建取 [idx-1] 逐字节一致；接入
   闸门=torch.equal 双路对拍 PASS；播种约束不满足的任务禁用；task_sha256 变化 → 与改动前
   历史轮不可比），消除全量构建墙钟——`--cpu-construct` 只治构建期 NPU 发射放大、治不了
   CPU 构建墙钟，二者正交可叠加；②**仿真预算自定时**——forward 前启动 Timer 到点自发
   SIGINT（与 collect.sh 外部 SIGINT 同通路：KillBinaryProcess → existing data saved），
   构建期/编译期不计入预算，`--timeout` 退化为兜底（建议 900s）。只有预算内自然完成并
   输出独立 DONE 行才证明执行完整；无 DONE 一律 fail，trace 尾段只能辅助定位截断，
   不得替代应用完成证据。约束、模板、参照实例与 round_meta 记录要求见
   `references/driver-acceleration.md` 与 `references/examples/`。

0. **pipe 占比是方向不是结论**：占比回答「往哪钻」，归因的依据是 bubble_gap / IR / 峰值对拍定位到的层级 / 变量 / 源码行级根因；总表占比禁止直接驱动建议。
1. **先上板后仿真**：上板秒级定对象、出总表；仿真是指令级、慢而贵，只回答「为什么有空泡」。
2. **默认形态 ≠ 异常**：A3 上 V 侧 ub=1、两代 arch l0c=1 是 multibuffer_mode 默认形态；归因前先核实实际下发值（compiler-options.md「A3/A5 差异附录」）。
3. **busy 不足时优先减少空泡**：禁止绕开空泡证据转去优化非掩盖 pipe；双缓冲、流水重排、增加并行度可以作为消空泡手段，但必须由 trace 的缺失掩盖对、WAIT_FLAG 或 CV 阻塞证据驱动，不能无证据盲调。
4. **上板与仿真边界**：上板 >80% 仅作展示标记；`scalar_dominant` 只属于仿真 ratio。上板全部 ≤80% 只表示不标上板 bound，不能据此推出空泡；下一步由本 skill 采集 获取完整 trace（已有本轮完整产物则复用），用 ratio / busy / overlap / bubble_gap 判定 bound 与具体缺失掩盖对。
5. **bound 会转移**：每轮优化后占比重新洗牌，必须重新上板 + 重采仿真/IR，禁止沿用旧结论。
6. **数据可比性**：每版归因只消费同代码指纹证据；代码改过，旧采集数据不能用于新一轮归因。跨轮归因对比与优化收益比较分别遵循本文「跨轮对比：复现与优化收益」：优化前后可有不同 impl，但记录两版指纹，在相同真实 workload/环境/测量方式下比较 wall time 或同口径绝对周期，不能相减 pipe 占比宣称加速。

## 边界与禁止

- 本 skill 负责采集与归因，但**不定义优化技术、不维护第二套优化目录**——
  修复落地由调用方交给 `triton-latency-optimizer`。
- **禁止用 mini 几何/随机构造冒充真实测试 case**（降级使用时必须显著标注）。
- **禁止交付不完整的部分采集数据**——四类产物（存在的核侧各自 instr/code CSV 非空 + trace.json +
  visualize_data.bin）缺一、日志缺独立 DONE 行或发生窗口截断均 fail，转策略 B；
  即使四类文件齐全也不得交付截断数据，偏置占比不得流入诊断。
- **禁止跳过策略 B 复验**；复验失败的缩小副本禁止进入采集。
- **禁止将 `comparability.comparable=false` 的跨轮数据直接用于同版本归因对拍**；
  优化前后收益比较须另行满足「跨轮对比：复现与优化收益」的条件。
- 禁止在数据不齐（状态表有缺行、清单缺 workload 映射）时宣告采集完成。
- 禁止编造采集数据；禁止修改被测算子代码（采集是只读观测，驱动脚本只构造输入）。
- 禁止无采集证据下结论（含「硬件极限 / 不可优化」类判断）；数据缺口在报告显式标注。
- 仿真采集必须走本 skill 采集层（`collect.sh` / `collect_all.sh`），不得另写脚本绕过；上板 `msprof op`（秒级）由采集层 C1 直接执行。
- 本 skill 对被测代码**只读**；优化建议交主 agent / triton-latency-optimizer 落地。
- 禁止静默丢弃与预期不符的判定结果；判定表未命中的异常模式如实上报。
- 禁止采集/分析失败时省略报告节：失败必须以失败块形式留在原节。
- 禁止发明节号 / 接口名 / 模式名：报告节结构照 `references/report-templates.md` 固定模板（profiling.py archive check 拦截自造章节号）；引用上游接口前必须查其文档原文。
- 替代路径 ≠ 豁免：无 sketch → 按 design-ceiling-derivation.md S1' IR 重建；采集失败 → 失败块。均须执行并在产物标注 provenance / 失败原因。

## 脚本工具

| 脚本 | 用途 |
|---|---|
| `scripts/dispatch_kernel_enumerate.py <impl.py>` | 采集前 AST 枚举全部 `@triton.jit` 算子 kernel（排除 framework 辅助 kernel，步骤 0 硬门禁） |
| `scripts/dispatch_probe.py --impl --task --output [--reuse-from]` | 真实 NPU 逐 case 探测 dispatch 路径 → `sim_dispatch_matrix.json`（内嵌环境指纹，指纹一致且矩阵完整才可复用） |
| `scripts/select_sim_case.py --matrix --impl --task --output-dir [--paths\|--case\|--shrink-spec\|--cpu-construct]` | 中位数选典型 case + 策略 B 收缩与强制复验 → 驱动脚本 + `sim_selection.json` |
| `scripts/collect.sh --case <py> --kernel <name> [--tag roundN] [--timeout 180] [--meta <json>]` | 单 kernel 采集（策略 A 窗口采集）+ 两态判读 + 关联元数据 |
| `scripts/collect_all.sh --selection <json> [--only k1,k2] [--jobs 4]` | 多 kernel 并行编排，失败按单 kernel 粒度重采 |
| `scripts/build_sim_index.py --workdir --tag [--soc]` | 组装 `sim_index.json` 总清单（workload↔产物映射 + comparability） |
| `scripts/profiling.py collect target\|board\|roofline\|side-issues\|chip-spec\|ir-replay` | C0 选对象 / C1 上板解析与附带问题 / C2 IR 重放 |
| `scripts/profiling.py trace analyze\|wait\|blocking\|dual-pipeline\|rvec-idu` | A1+A2 仿真 trace 统一分析（ratio/busy/overlap/bubble_gap） |
| `scripts/profiling.py sketch model\|traffic\|audit\|peak-gap` | A3 草图与搬运冗余、A4 峰值缺口对拍 |
| `scripts/profiling.py ir locate\|dual-buffer\|last-pass\|read-duplication\|diff-pass\|variants` | A5 IR 形态归类与取证 |
| `scripts/profiling.py archive import-simulator\|check` | Simulator 整轮交接与归档自检 |

## 参考资料

| 文档 | 用途 |
|---|---|
| `references/optimization-point-map.md` | 症状 → 优化点编号映射（引用 latency-optimizer Index.md，含漂移校验） |
| `references/msprof-simulator.md` | 环境准备、采集命令、策略 A/B/C、产出结构、卡死排查、board 降级 |
| `references/driver-acceleration.md` | 采集加速驱动（单 case 构建 / 仿真预算自定时） |
| `references/examples/` | 驱动与 task 接口参照实例 |
| `references/simulator-bubble-analysis.md` | trace 解析口径（pipe/区间/重叠度/WAIT_FLAG/18 pipe 动态发现） |
| `references/dual-pipeline-judgment.md` | 双流水判定（C/V 侧内掩盖 ≥30%、mark 决策树、双地址、pc 乒乓） |
| `references/dual-pipeline-attribution.md` | 双流水关卡归因（症状 → 依赖边 → 标记/地址 → 循环结构） |
| `references/dual-pipeline-compilation-chain.md` | 双流水编译机制链（逐 pass 源码摘录） |
| `references/compiler-options.md` | 编译选项查表（multibuffer / cv-pipelining / sync-solver） |
| `references/board-bound-analysis.md` | 上板 pipe 占比判定表与附带问题（不均衡 / Bank / L2） |
| `references/profiling.md` | 上板 CSV 字段与采集命令参考 |
| `references/ir_dump.md` / `references/ir_reading.md` | IR dump 与阅读方法 |
| `references/sketch-redundancy-flow.md` / `references/design-ceiling-derivation.md` | 草图冗余与 ceiling sketch 推导 |
| `references/channel-traffic-audit.md` | A4 CSV 实测速率 runbook 与 MFU 解读 |
| `references/report-templates.md` | 报告模板（主报告七节 / 总表规则 / 子报告 A、B） |
| `references/kernel_sketch_example.json` / `references/sketch_reconstructed_example.txt` | 草图与重建示例 |
