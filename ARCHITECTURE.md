# VisionAgent 架构设计

> 面向视觉数据闭环的 **工作流优先（workflow-first）、Agent 为辅（agent-assisted）** 平台。
> 版本：v0.1（初版骨架，2026-11）

---

## 0. 一句话定位

把「视觉数据生产」拆成**可编排的工作流**，把每个环节的算法能力拆成**可复用的 Skill**；
Agent 不直接干活，只负责**生成/修补工作流、补参数、审阅结果、解释失败**——所有真实计算都由工作流 + Skill 完成，保证可复现、可审计、可回放。

---

## 1. 为什么不是「Agent 平台」而是「工作流平台 + Agent 外壳」

| 维度 | Agent 主导 | 本平台：Workflow 主导 + Agent 辅助 |
|---|---|---|
| 可复现性 | 每次对话路径不同，难复现 | 工作流 YAML 固化全部步骤/参数，同一输入必得同一流程 |
| 成本 | LLM 反复推理编排，token 高 | LLM 只在建图/审阅时调用一次，批量任务全走本地模型 |
| 可靠性 | 模型幻觉导致流程漂移 | DAG 静态校验 + 端口类型检查 + 断点续跑 |
| 调试 | 黑盒 | 每步产物、事件、指标、耗时全部落盘可查 |
| 人机协作 | 弱 | 工作流可视化、单步重跑、参数表单自动生成 |

Agent 的价值被限制在「**难形式化的决策**」：把自然语言需求翻译成工作流、在 30 个 skill 里选对组合、看标注结果说"第 12 张漏了叉车"、失败时判断是显存不足还是路径写错。这些恰好是 DAG 无法静态表达的。

---

## 2. 分层架构

```
┌──────────────────────────────────────────────────────────────────────┐
│  Surfaces   CLI(va)  ·  Web UI(Runs/Workflow/Skill/Gallery)  ·  Agent │
├──────────────────────────────────────────────────────────────────────┤
│  Agent Layer   planner(自然语言→WorkflowSpec) · reviewer(结果审阅)     │
│                tools(由 SkillManifest 自动生成 function schema)        │
├──────────────────────────────────────────────────────────────────────┤
│  Workflow Engine   编译器(校验/拓扑/类型) · 执行器(并发/when/foreach/   │
│                    retry/timeout) · 状态机(断点续跑) · 事件流 · 产物寻址 │
├──────────────────────────────────────────────────────────────────────┤
│  Skill Layer    dataset.*  label.*  autolabel.*  viz.*  train.*        │
│                 export.*   eval.*   log.*    agent.*   （统一契约）      │
├──────────────────────────────────────────────────────────────────────┤
│  Kernel   contracts(端口/清单/结果) · registry · context · artifacts    │
│           expr(安全表达式) · config · logging · errors                  │
└──────────────────────────────────────────────────────────────────────┘
```

**单向依赖**：Surfaces → Agent/Engine → Skill → Kernel/Shared。Kernel 不 import Skill；Skill 不 import Engine；Agent 只通过 Registry + Engine 公共 API 工作。

---

## 3. 核心抽象

### 3.1 Skill = 能力原子（唯一真相源）

一个 Skill 是一个**带类型的纯函数 + 一份清单**：

```python
class YoloAutolabel(Skill):
    id = "autolabel.yolo"            # 全局唯一，namespace.action
    name = "YOLO 模型自动标注"
    category = "autolabel"
    Inputs = {"images": PortSpec(type="image_dir", required=True),
              "model":  PortSpec(type="model", default="yolo11n.pt")}
    Outputs = {"labels": PortSpec(type="label_set"),
               "preview": PortSpec(type="image_dir"),
               "summary": PortSpec(type="json")}
    Params = YoloAutolabelParams      # pydantic → JSON Schema 自动生成表单

    def run(self, ctx, inputs, params) -> SkillResult: ...
```

一份 manifest 同时喂给 4 个消费者，这是整个设计的关键杠杆：

| 消费者 | 用途 |
|---|---|
| Workflow 编译器 | 校验端口连通性、必填项、参数合法性 |
| Web UI | 由 `params_schema` 自动渲染表单，无需前端写死 |
| Agent | 自动生成 function-calling 工具描述，无需手写 prompt |
| CLI | `va skills show autolabel.yolo` 直接输出文档 |

### 3.2 Workflow = 编排一等公民

YAML 声明式 DAG，端口用 `${...}` 表达式绑定：

```yaml
apiVersion: visionagent/v1
kind: Workflow
name: yolo-prelabel
inputs:
  images: {type: image_dir, required: true}
  model:  {type: model, default: yolo11n.pt}
params:
  conf: 0.25
steps:
  - id: scan
    skill: dataset.scan
    with: {source: "${inputs.images}"}
  - id: detect
    skill: autolabel.yolo
    with: {images: "${steps.scan.outputs.images}", model: "${inputs.model}"}
    params: {conf: "${params.conf}", save_preview: true}
  - id: sheet
    skill: viz.contact_sheet
    with: {images: "${steps.scan.outputs.images}", labels: "${steps.detect.outputs.labels}"}
outputs:
  labels: "${steps.detect.outputs.labels}"
  preview: "${steps.detect.outputs.preview}"
```

引擎能力（v0.1 已实现）：端口类型校验 · 拓扑排序 + 环检测 · 并发执行 · `when` 条件 · `foreach` 批处理（含并发） · `retry` 退避 · `timeout` · `continue_on_error` · 断点续跑（input_hash 命中即复用） · 事件流 `events.jsonl` · 产物 sha256 寻址。

### 3.3 Artifact = 可寻址产物

任何落盘产物（标签目录、可视化图、模型、报告）都登记为 Artifact：
`id / kind / path(相对 run 目录) / sha256 / size / meta`。
下游拿到的不是裸路径，而是带指纹的引用 → 支持"这个标签文件是哪次运行、哪个模型、什么参数产出的"全链路溯源。

### 3.4 Run = 一次可回放的执行

```
runs/<run_id>/
├─ run.json            # 工作流源码 + 解析后输入/参数 + 环境快照 + 状态
├─ events.jsonl        # 结构化事件流（UI 时间线 / SSE 订阅源）
├─ run.log             # 人类可读日志
├─ steps/<step_id>/
│   ├─ state.json      # 状态/尝试次数/input_hash/输出/错误
│   ├─ out/            # 该步产物
│   └─ logs.txt
└─ outputs.json        # 工作流最终输出
```

断点续跑：`va run flow.yaml --resume <run_id>` 只重跑失败/未执行步骤；输入指纹未变的成功步骤直接复用。

---

## 4. Skill 能力地图（v0.1 目标）

| 命名空间 | Skill | 说明 |
|---|---|---|
| `dataset.*` | `scan` `ingest` `split` `stats` | 素材扫描去重、导入工作区、划分 train/val、类别分布统计 |
| `label.*` | `read` `write` `convert` `validate` `merge` `statistics` | YOLO / COCO / LabelMe / CSV 互转、合法性校验、多源合并 |
| `autolabel.yolo` | `yolo` | 已有 YOLO 权重批量推理出标签 + 可视化预览 + 低置信度清单 |
| `autolabel.vlm` | `vlm` `vlm_verify` | 多模态大模型批量标注、二次复核（图文对齐/漏标检测） |
| `viz.*` | `overlay` `contact_sheet` `compare` `report` `histogram` | 单图/批量叠框、九宫格总览、人工 vs 自动对比、HTML 报告 |
| `train.*` | `yolo` `resume` | Ultralytics 训练（子进程、指标落盘、CPU 可跑） |
| `export.*` | `onnx` `torchscript` `openvino` | 模型导出 |
| `convert.*` | `dataset` `model` | 数据集格式/模型格式转换（含第三方标注平台迁移） |
| `eval.*` | `detect` `report` | mAP/PR 曲线、逐类指标、混淆矩阵 |
| `log.*` | `event` `snapshot` `report` | 结构化日志、环境/版本快照、运行总结报告 |
| `agent.*` | `plan` `review` `explain` | Agent 能力本身也以 Skill 暴露（可被工作流调用，可被测试） |

> 「所有能力都化成 skill」的判据：它能否被单独测试、单独复用、单独在 UI 里点一下跑？
> 日志不是 `print`，而是 `log.event`/`log.report` 这类可编排节点。

---

## 5. Agent 层设计（辅，不是主）

```
用户自然语言
   │
   ├─ planner ──→ WorkflowSpec ──→ 编译器校验 ──→ 修复循环(≤3) ──→ 执行
   │      ↑            │
   │      └── skill 目录(manifest 自动汇总，含参数 schema)
   │
   ├─ reviewer ──→ 读 run 产物（标签统计+抽样图） ──→ 结构化问题清单
   │
   └─ explain ──→ 读 events.jsonl + 错误栈 ──→ 人话解释 + 修复建议
```

约束：
1. Agent 输出必须是**可校验的结构化对象**（WorkflowSpec / IssueList），不是自由文本；
2. 生成后必须过编译器校验，失败带错误回灌重试，最多 3 轮；
3. 无可用 LLM（无 key / 离线）时降级为**模板规划器 + 规则审阅器**，功能可用但泛化能力下降，绝不假装成功；
4. Agent 不直接改文件、不执行任意命令；要动数据就产出一个工作流，交引擎执行（可审计）。

---

## 6. 技术选型

| 关注点 | 选择 | 理由 |
|---|---|---|
| 语言/运行时 | Python 3.11 + venv(--system-site-packages 复用 ultralytics/torch) | 与既有 visionplatform 生态一致 |
| 数据契约 | pydantic v2 | JSON Schema 免费产出，UI/Agent 直接复用 |
| 工作流格式 | YAML + `${}` 表达式 | 人可读、diff 友好、适合 git |
| 表达式求值 | 自研 AST 白名单求值器 | 绝不用 `eval`，防注入 |
| 状态存储 | 文件系统（JSON/JSONL）+ 原子写 | 零外部依赖、可直接观察、易备份 |
| Web | FastAPI + 原生 HTML/CSS/JS 设计系统（token 化 + 明暗双主题 + 动效），无 npm/CDN | 与现有平台风格一致，部署简单、离线可用；规范见 `docs/ui-design.md` |
| 训练/推理 | Ultralytics（可选依赖，惰性导入） | 已有权重与经验可复用 |
| 并发 | 线程池（IO/GPU 推理）+ 子进程（训练） | GIL 不影响 torch/网络 IO |

---

## 7. 目录结构

```
visionagent/
├─ ARCHITECTURE.md           # 本文
├─ docs/skill-spec.md        # Skill 开发契约（写 skill 必读）
├─ docs/workflow-spec.md     # 工作流 DSL 参考
├─ config/
│   ├─ platform.yaml         # 平台配置（路径/并发/缓存）
│   ├─ providers.example.yaml# LLM/VLM provider 模板
│   └─ workflows/*.yaml      # 内置工作流预设
├─ src/visionagent/
│   ├─ kernel/               # 契约、注册表、上下文、产物、表达式、日志、配置
│   ├─ shared/               # 跨 skill 复用的纯工具：labels/images/geometry/draw
│   ├─ workflow/             # 编译、执行、状态、断点续跑
│   ├─ skills/               # 能力包（每个子包一组 skill）
│   ├─ agent/                # LLM 适配、planner、reviewer、tools
│   ├─ server/               # FastAPI + static
│   └─ cli.py
├─ tests/                    # unit / e2e / fixtures
├─ tools/                    # 演示数据生成、冒烟脚本
├─ data/                     # 素材（gitignore）
└─ runs/                     # 运行产物（gitignore）
```

---

## 8. 扩展点（怎么长出新能力）

1. **加 skill**：新建 `skills/<ns>/<name>.py`，继承 `Skill`，声明端口与 Params，实现 `run`；在包 `SKILLS` 导出即可被自动发现。无需改引擎、UI、CLI。
2. **加工作流**：写 YAML 丢进 `config/workflows/`，`va workflows` 自动列出。
3. **加 provider**：实现 `agent/llm.py` 的 `Provider` 协议（chat + vision），配置里注册。
4. **加执行器**：新 Skill 需要外部服务（如标注平台 API）时，把客户端封装进 skill 内部，引擎无感。
5. **改界面**：只在 `server/static/style.css` 的 token 层与组件层动；新组件必须用 token、覆盖明暗两套并跑 `tools/ui_probe.py` 回归，见 `docs/ui-design.md`。

---

## 9. 安全与边界

- 路径：所有读写限制在 `VISIONAGENT_HOME` 与显式白名单内；拒绝 `..` 穿越、UNC、符号链接逃逸。
- 上传：仅接受图片/标签/权重白名单扩展名，校验魔数与大小；权重仅接受可信来源。
- 表达式：白名单 AST（无 `eval/exec/import/open`），属性访问只允许 mapping key。
- 进程：训练子进程隔离，超时可终止；不继承父进程敏感环境变量（除显式声明）。
- 默认只监听 `127.0.0.1`，无鉴权，不可直接暴露公网。

---

## 10. 路线图

- **v0.1（本次）**：内核 + 引擎 + 10 类 skill + CLI + Web 控制台 + Agent 规划/审阅（可降级） + e2e 演示。
- **v0.2**：跨 run 内容寻址缓存、工作流版本迁移、多人项目隔离、SQLite 索引加速。
- **v0.3**：VLM 主动学习闭环（低置信度 → 人工复核 → 再训练）、主动采样、主动学习指标看板。
- **v1.0**：分布式执行器（多机多卡）、标注平台双向同步、权限与审计。
