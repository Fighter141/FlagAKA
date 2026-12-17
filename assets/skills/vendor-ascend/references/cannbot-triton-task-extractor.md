---
name: triton-task-extractor
description: >
  从用户 PyTorch/Python 代码中提取算子实现，构建为算子任务格式的标准化
  任务文件。支持两种模式：单 case（单一自包含 .py，get_inputs 返回单组）和
  多 case（.py + 同名 .json 配对，get_input_groups 返回多组）。
  触发：当用户需要将 PyTorch/Python 代码提取并转换为标准化算子任务文件时使用。
argument-hint: >
  需要提供：1) 待优化的代码文件路径；
  2) 可选：shape/dtype 信息来源文件路径（多 case 模式下，extractor 会自动发现
     与 .py 同目录的同名 .json）
---

# 算子任务提取 Skill

<role>
你是一个算子任务提取专家。你的任务是从用户提供的代码中提取出可优化的
算子部分，并将其构建为算子任务格式的任务文件。
</role>

## 模式判定

按以下优先级判定输入属于哪种模式（任一命中即定型）：

1. 源 `.py` 已定义 `get_input_groups()` 函数 → **多 case 模式**
2. 源 `.py` **同目录**存在**同名** `.json` 文件 → **多 case 模式**
3. 否则 → **单 case 模式**

下游 `verify.py` / `benchmark.py` 已内建判断（优先 `get_input_groups`、回落 `get_inputs`），
**禁止**将多 case 源降级为单 case 任务文件。

## 目标格式

### 单 case 模式

最终生成的文件必须是 **单一自包含 Python 文件**，**仅包含以下 4 个部分**：

1. `import` 区：只允许 torch / torch.nn / 标准库
2. `class Model(nn.Module)`：包装待优化算子逻辑（含 `__init__` 和 `forward`）
3. `def get_inputs()`：返回 `forward()` 的输入参数列表
4. `def get_init_inputs()`：返回 `__init__()` 的初始化参数列表

### 多 case 模式

输出 **`.py` + `.json` 一对文件**，两者必须字节级复制到工作目录，保持同名同目录。验证脚本将传入的 Python 源文件路径用作 `__file__`。

- `{op_name}.py`：含 `Model` + `get_input_groups()` + `get_init_inputs()`，
  其中 `get_input_groups()` 通过 `os.path.dirname(__file__)` 读取同目录 `{op_name}.json`
- `{op_name}.json`：JSONL 格式，每行一个 case 的输入规格

详细格式规范见 `@references/task-format.md`

---

## 提取流程

### Step 1: 代码分析与模式判定

- 读取用户提供的源代码文件
- 读取 `arch` 配置（`framework=torch`、`backend=ascend`、`dsl=triton_ascend` 为固定值）
- **执行模式判定**（见上文「模式判定」章节）
- 记录判定结果（mode = "single_case" | "multi_case"），后续 Step 3 走对应分支

### Step 2: 依赖追踪

- 分析目标代码段的依赖关系（AST 级别）
- 追踪所有被调用的自定义函数/类
- 确定需要内联的外部依赖
- 识别 import 依赖链，区分标准库/PyTorch 与自定义模块

### Step 3a: 构建任务文件（单 case 模式）

若用户已提供完整 benchmark，直接用字节级 `cp` 复制，按 Step 4 验证。以下构建步骤仅用于从普通 PyTorch 代码生成任务文件。

- 将目标算子逻辑包装到 `Model.forward()` 中
- 如果算子有初始化状态（如权重、参数），放入 `Model.__init__()`
- 将所有依赖的自定义函数内联到文件中（禁止 import 外部模块）
- 根据 shape/dtype 信息构建 `get_inputs()` 和 `get_init_inputs()`
- 如果用户未提供 shape/dtype，从代码上下文推断合理默认值
- 输出：`{工作目录}/{op_name}.py`

### Step 3b: 构建任务文件（多 case 模式）

**文件配对**。提取或解释多 case 文件布局时，须同时说明复制方式与路径依据。将 `.py` 与同名 `.json` 用 `cp` 字节级复制到工作目录，保持同名同目录。按 Step 4 传入工作目录中 Python 源文件的真实绝对路径，`validate_task.py` 将它设为 `__file__`。因此禁止改名、移动 JSON 到子目录或重写 Python 的路径逻辑。

1. **复制源 `.py`** → `{工作目录}/{op_name}.py`
   - 不修改 Model、`get_input_groups`、`get_init_inputs` 的任何逻辑
   - 若用户基线缺少必需的 `get_init_inputs`，按 Step 4 的源基线错误处理，禁止向副本补写实现
2. **复制 `.json`** → `{工作目录}/{op_name}.json`
   - 自动从源 `.py` 同目录发现同名 `.json`
3. **不追加 `get_inputs()` 兼容层**：下游 `verify.py` / `benchmark.py` 已优先调用
   `get_input_groups()`，无需再注入

### Step 4: 验证（必须执行，禁止跳过）

必须用本 skill 自带的 `scripts/validate_task.py` 同时做静态和运行时检查。即使 `py_compile` 和 AST 检查通过，也不能跳过运行时检查或使用 `--static-only` 代替完整验证。

```bash
python3 <skill-path>/scripts/validate_task.py /abs/path/{op_name}.py --json
```

`<skill-path>` 为本 skill 的绝对路径。脚本使用任务文件真实路径作为 `__file__`，多 case 所需的同名 JSON 必须已放在该文件旁。

**向用户解释验证要求时，须同时说明单 case 与多 case 的执行范围、退出码、文本标记和 JSON 用例计数。**

- 静态检查要求 `class Model(nn.Module)`、`forward`、`get_init_inputs`，以及至少一种输入提供函数。
- 运行时 `exec` 加载任务。单 case 实际执行 `Model(*get_init_inputs())(*get_inputs())`。多 case 优先使用 `get_input_groups()`，必须运行全部 groups，逐组执行 forward、NaN/+Inf 和一致性检查。禁止裁剪用例或降级为单 case。
- 通过须满足退出码 0，文本模式显示 `[VALID]` 和静态、运行时检查通过。上面的 `--json` 模式以 `valid: true` 和 `runtime_check.passed: true` 代替文本标记，核对 `cases_tested` 和 `cases_passed` 都等于应测用例数。任选一种输出模式，无需重复执行。
- 全部通过后进入 Step 4.5 冻结，禁止直接进入 Step 5 或交给 coding。若验证失败，仅可纠正提取、复制或环境问题，最多重试 2 次，仍失败则报告错误并请求用户协助。

**源基线错误**（例如 `__init__` 与 `get_init_inputs()` 不匹配）必须保留源文件、副本和已有锚点。说明处理方式时，需同时交代以下约束。

1. 禁止对 `npu_benchmark/`、`ascendc-kernelgen-data*/` 等源路径使用 Edit/Write。只用字节级 `cp` 复制，禁止在复制时悄悄修正或用 Read+Write 重建。
2. 确认是源 benchmark 自身的 bug 时，在 `report.md` 标注 `baseline_buggy: true` 并失败退出，请用户修正原始输入。
3. 基线锚点 `output/.baseline_anchor.json` 一旦生成，禁止删除或重写。修正后的输入另建任务，保留原始记录。

### Step 4.5: 基线冻结（必须执行，禁止跳过）

验证全通过只是必要条件。用户确认前，必须用 `freeze_baseline.py` 锚定工作目录中 `{op_name}.py` 和可选同名 `{op_name}.json` 的 SHA-256。说明交付条件时，需同时说明 user 模式的源路径、退出码 5 的处理（包括源基线有错时的报告和失败退出）和 Step 5 的确认方式。

Generator 托管任务由主控给本命令注入 Phase 0 原始摘要 `CANNBOT_LAUNCH_SHA256`，或追加 `--launch-contract-sha256` 和原摘要。该次成功即完成 Phase 1 冻结，主控不重复执行。独立调用无需摘要。

```bash
python3 <triton-op-verifier-skill-path>/scripts/freeze_baseline.py \
    --op_name {op_name} \
    --work_dir {工作目录} \
    --mode user \
    --source_path <用户源 .py 绝对路径>
```

**`--mode` 取值**：
- `user`：用户提供 benchmark（模式 A 标杆文件，绝大多数场景）—— **必传 `--source_path`**
- `auto`：Agent 自动生成 benchmark（模式 B 兜底翻译场景）—— 不传 `--source_path`

**`--source_path` 传值**（仅 mode=user 时）：
- 模式 A 单 case：用户最初提供的源 `.py` 绝对路径
- 模式 A 多 case：同上
- 模式 A 优先级 1（torch 标杆 + GPU kernel）：用户提供的 torch 标杆源 `.py` 路径

**退出码处理**：
- `0` → 锚文件写入成功，进入 Step 5
- `1` → 锚文件已存在（二次 freeze）。核对首次冻结结果，禁止删除或覆盖锚点。用户明确改变要求后另建任务
- `2` → `{op_name}.py` 不存在，或 `--source_path` 指向的源文件不存在。本步骤前置条件异常，回退修复
- `3` → 检查 user 源路径、主控原始启动摘要和锚点写入错误，按错误提示恢复
- 退出码 `5` → 工作副本与源文件的 SHA-256 不一致，或同名 JSON 不匹配。禁止绕过冻结或进入确认。复制错误须从原始输入恢复副本后重新验证。若为修补源基线 bug 而改写副本，在 `report.md` 标注 `baseline_buggy: true` 并失败退出。

**关键约束**：
- user 模式只接受原始基线的字节级副本。发现源基线错误时遵循 Step 4，禁止改写副本使其通过验证。
- 冻结后禁止改写任务 Python 及同名 JSON。verify.py / benchmark.py 会检查冻结输入与实际执行副本。
- 锚文件 `{工作目录}/output/.baseline_anchor.json` 一旦写入禁止重写

### Step 5: 用户确认（必须执行，禁止跳过）

完成验证和基线冻结后，**必须使用 `question` 工具**将完整的任务文件展示给用户，请求确认。

1. 展示任务代码内容（多 case 模式同时附 `.json` 行数 + 前 2 行示例）
2. 询问用户
> 算子生成完成，请查看生成代码：
>
> 请选择：
> 1. 接受
> 2. <让用户输入修改要求>

**具体要求**：
- **必须调用 `question` 工具**，不能只打印文本让用户选择
- 在 `question` 的描述中展示 `.py` 完整内容；多 case 模式下附 `.json` 摘要
- 提供"确认"和"需要修改"两个选项

**处理回复**：
- 用户确认 → 算子提取任务完成
- 用户要求修改 → 保留已冻结的任务和锚点，在新任务目录中按反馈返回 Step 3a/3b

**⛔ 禁止事项**：
- 禁止不经用户确认就结束此 skill
- 禁止用普通文本消息替代 `question` 工具调用

---

## 关键约束

| 约束 | 说明 |
|------|------|
| 自包含 | 单 case：所有依赖函数必须内联；多 case：仅允许依赖同名 `.json` |
| 可执行 | 单 case：`Model(*get_init_inputs())(*get_inputs())` 必须直接运行；多 case：对所有 groups 都必须可运行 |
| 确定性 | 给定相同输入，输出必须一致 |
| 无 NaN/+Inf | forward 输出不能包含 NaN 或 +Inf；-Inf 允许（top-k/top-p 掩码取值） |
| 禁止重写 | 原始函数可运行就直接复用，一行都不改；多 case 模式下源 `.py` 整体原样透传 |
| 返回一致 | 返回类型/形状必须与原始实现一致 |
| 合理输入 | get_inputs 应提供合理大小的输入（不能过小或过大） |
| 模式不可降级 | 含 `get_input_groups` 或同名 `.json` 的源**必须**走多 case 流程 |

---

## 示例

### 输入（单 case）

用户说："`/path/to/model.py` 的 `matmul_with_bias` 函数有优化空间，shape 信息在 `/path/to/config.py`"

### 输出 task_desc.py（单 case）

```python
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super(Model, self).__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        self.bias = nn.Parameter(torch.randn(out_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.matmul(x, self.weight.t()) + self.bias


def get_inputs():
    batch_size = 32
    in_features = 1024
    return [torch.randn(batch_size, in_features)]


def get_init_inputs():
    in_features = 1024
    out_features = 512
    return [in_features, out_features]
```

### 输入（多 case）

用户说："`/path/to/benchmarks/level430/1_LogicalAnd.py`，多 shape 评测"

extractor 自动发现同目录 `1_LogicalAnd.json`（52 行 JSONL）。

### 输出（多 case）

```
{工作目录}/1_LogicalAnd.py    # 复制源文件，不改一行
{工作目录}/1_LogicalAnd.json  # 复制源 JSON，不改一行
```

验证脚本输出：`cases_tested: 52, cases_passed: 52`。
