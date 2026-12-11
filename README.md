# Acumen

**工作流优先（workflow-first）、Agent 为辅的视觉数据平台。**

> Acumen：敏锐的洞察。从毫厘之间的像素差异看清整批产品的质量。
> 出品：Acumen。
>
> 仓库与命令仍使用技术标识 `visionagent` / `va`（包名、CLI、环境变量不随品牌改名）。

把视觉数据生产拆成可编排的工作流，把每个环节的算法能力拆成可复用、可单独测试的 **Skill**；
Agent 只负责把自然语言变成工作流、补齐参数、审阅结果、解释失败——所有真实计算都由工作流 + Skill 完成，
因此每一步都可复现、可审计、可断点续跑。

```
图片/视频素材 ──► 工作流(YAML DAG) ──► Skill(能力原子) ──► 产物(标签/模型/报告)
                        ▲                    │
                        └──── Agent(规划/审阅/解释) ◄── 事件流 + 指标
```

---

## 1. 快速开始

```powershell
# 环境（已就绪；换机器时用 Python 3.10+）
cd visionagent
python -m venv .venv --system-site-packages   # 复用 ultralytics/torch，省几个 G
.\.venv\Scripts\pip install -e ".[dev]"

# 自检
.\.venv\Scripts\python.exe -m visionagent.cli doctor

# 看看有什么能力
.\.venv\Scripts\python.exe -m visionagent.cli skills list

# 跑一个最小工作流
.\.venv\Scripts\python.exe -m visionagent.cli run hello -i name=世界

# 自然语言 → 工作流草案（Agent 入口，无 LLM 时走模板降级）
.\.venv\Scripts\python.exe -m visionagent.cli plan "用已有 YOLO 模型给图片做预标注并出报告" --save mine.yaml

# 启动 Web 控制台
.\.venv\Scripts\python.exe -m visionagent.cli serve --port 8770
# 浏览器打开 http://127.0.0.1:8770
# 使用说明书：http://127.0.0.1:8770/manual（或控制台左侧「使用说明」）
```

> 装了控制台脚本后也可以直接 `va run hello`（`.venv\Scripts\va.exe`）。

### 使用说明书

- 控制台内：左侧导航 **使用说明**、顶栏 **?**、设置 → 外观 → **打开说明书**，三处都能进；
- 直接访问：<http://127.0.0.1:8770/manual>；
- 源文件：`docs/manual.md`；改完运行 `python tools/build_manual.py` 重新生成页面（`--check` 可校验是否同步）。

手册包含：5 分钟上手、核心概念、控制台导览、命令行参考、7 个工作流怎么选、常见任务菜谱、接真实模型、数据备份清理、故障排查 FAQ、扩展开发、术语表。

### 三层结构：登录 → 选项目 → 工作台

1. **登录**：默认开启账号体系（管理员 / 操作员）。首次启动自动创建 `admin`，初始密码写入
   `config/initial_admin_password.txt`；单机自用可 `VISIONAGENT_AUTH=off` 关闭。
2. **启动器**：项目卡片（数据集/模型数量、上次运行），选定项目才进工作台。
3. **工作台**：概览 / 数据与模型 / 技能目录 / 工作流 / 运行监控 / 文件素材 / 设置。

模型配置、项目、用户都在 **设置** 里，不占一级导航。


### 账号与角色

| 能力 | 管理员 | 操作员 |
|---|---|---|
| 看 + 跑工作流 / Skill / 助手 | ✅ | ✅ |
| 改模型配置、管项目与数据集、删工作流 | ✅ | ❌ |
| 用户管理（增删改、重置密码） | ✅ | ❌ |

权限在后端强制（中间件 + 路由依赖），不是只隐藏按钮。

### 上传数据集 + 浏览器标注（YOLO 目标检测）

「数据与模型」→ **上传数据集**（图片或 zip，自动建 `images/ labels/ classes.txt`）→ **标注**：

- 拖拽画框、点框选中、拖动调整、`Delete` 删除、`1-9` 换类、`←/→` 切图、`Ctrl+S` 保存；
- 自动保存为 YOLO txt（`class cx cy w h` 归一化），左边缩略图带标注状态，顶部显示进度；
- 右侧可增删类别；产物直接给 `train-from-labels` 用。


### 交付包：一键出客户验收文档

运行监控里点「交付包」或 `va deliver <run_id>`，把一次运行汇总成**单文件 HTML**（离线可开、可打印）：
数据统计、类别定义、mAP/P/R、训练配方、逐步执行记录、样例图、**产物 sha256**、完整复现命令。
适合项目验收、客户汇报、审厂留档。


### 底部常驻助手（一句话指挥平台）

页面底部常驻输入框，说人话就能干活：

```
跑 quick-prelabel，图片在 D:\data\demo\images，没有权重先用 mock
用 yolo26s 跑一遍 demo-dataset，另存为 demo-dataset-autolab
上次运行怎么样
刚才那次为什么失败
用 VLM 给图片打伪标签，然后出体检报告
```

- 「跑/执行」→ 直接启动运行，返回 run_id 与跳转按钮；
- 「用某模型跑某数据集 + 另存为」→ 自动编排「标注 → 校验 → 另存数据集 → 报告」四步任务，完成后发布为项目数据集；
- 「状态/为什么失败/清单」→ 规则路由（不过模型，不编造），毫秒级返回；
- 「描述想要的流程」→ 生成工作流草案并**自动保存到 `config/workflows/`**（同名不覆盖，内容一致时复用），可立即运行；
- `Ctrl+K` 聚焦，`Enter` 发送，`Shift+Enter` 换行；无可用模型时降级为关键词规则。


### 控制台长这样

支持**明亮 / 暗黑 / 跟随系统**三种外观（设置里切换，偏好存本浏览器），统一的设计 token、语义状态色与可关闭动效。
品牌色为Acumen红（`--accent-solid`：浅色 `#b3121f` / 深色 `#c8102e`），改一处 token 即可整体换色。









视觉规范（token、字体、组件、可访问性、验收清单）见 [docs/ui-design.md](docs/ui-design.md)，
本轮改动与验收记录见 [docs/WORKBENCH.md](docs/WORKBENCH.md)，历史交付验收见 [docs/ACCEPTANCE.md](docs/ACCEPTANCE.md)。

> 控制台内嵌 **VisionAgent Sans**（Noto Sans SC 子集，约 1.8MB，SIL OFL 1.1），离线可用、
> 换机器渲染一致；改界面文案后跑 `python tools/build_font.py` 重新生成子集（会自动并入新用字），
> `python tools/build_font.py --check` 可做自检。

> 截图调试参数：`?theme=light|dark`、`?motion=off`、`?settings=1`；
> 布局溢出/交互可用 `python tools/ui_probe.py --url ... --overflow` 回归。

### 生成演示数据

```powershell
.\.venv\Scripts\python.exe tools\make_demo_dataset.py --out data\demo --images 24
```

---

## 2. 一个真实工作流长什么样

`config/workflows/quick-prelabel.yaml`：用已有 YOLO 权重给一个图片目录打预标注，出总览图与报告。

```yaml
apiVersion: visionagent/v1
kind: Workflow
name: quick-prelabel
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
    retry: {max_attempts: 2}
  - id: check
    skill: label.validate
    with: {labels: "${steps.detect.outputs.labels}"}
  - id: sheet
    skill: viz.contact_sheet
    with: {images: "${steps.scan.outputs.images}", labels: "${steps.detect.outputs.labels}"}
  - id: report
    skill: viz.report
    with: {labels: "${steps.detect.outputs.labels}", preview: "${steps.detect.outputs.preview}"}
outputs:
  labels:  "${steps.detect.outputs.labels}"
  preview: "${steps.detect.outputs.preview}"
  report:  "${steps.report.outputs.html}"
```

运行：

```powershell
va run quick-prelabel -i images=D:\data\demo\images -p conf=0.3
va run quick-prelabel -i images=D:\data\demo\images --run-id my-run
va run quick-prelabel -i images=D:\data\demo\images --run-id my-run --resume   # 断点续跑
```

---

## 3. 内置能力（Skill）
| 命名空间 | Skill | 用途 |
|---|---|---|
| `dataset.*` | `scan` `ingest` `split` `stats` | 素材扫描去重、建数据集版本、分层划分、数据体检 |
| `label.*` | `convert` `validate` `merge` `statistics` `io` | YOLO/COCO/LabelMe/CSV 互转、合法性校验、人工+自动合并、统计 |
| `autolabel.yolo` | — | **已有 YOLO 模型批量自动标注** + 叠框预览 + 低置信度清单 |
| `autolabel.vlm` | — | **多模态大模型批量标注**（伪标签）+ 解析/去重/缓存 + 预览 |
| `autolabel.ultralytics` | — | **Ultralytics Platform VLM1（2B/4B）零样本标注**：按类别描述出框，自动限速/重试，产出 YOLO 标签、预览与摘要 |
| `viz.*` | `overlay` `contact_sheet` `compare` `histogram` `report` | 叠框、九宫格、人工 vs 自动对比、分布图、自包含 HTML 报告 |
| `train.yolo` | — | Ultralytics 训练（子进程、指标落盘、CPU 可跑） |
| `export.onnx` | — | ONNX / TorchScript / OpenVINO 导出 |
| `convert.*` | `dataset` `model` | 数据集/模型格式转换 |
| `eval.detect` | — | P/R/F1、mAP50、mAP50-95、逐类指标、PR 曲线数据 |
| `log.*` | `event` `snapshot` `report` `delivery_package` | 结构化审计事件、环境快照、运行总结报告、**客户交付包** |
| `agent.*` | `plan` `review` `explain` | 自然语言→工作流、标注审阅、失败解释 |
| `workflow.install` | — | 把生成/粘贴的工作流 YAML 校验后装入 `config/workflows/` |

`va skills show autolabel.yolo` 可以看端口、参数、JSON Schema —— 这份清单同时驱动 Web 表单和 Agent 工具描述。

### 内置工作流（`config/workflows/`）

| 工作流 | 链路 | 适用 |
|---|---|---|
| `quick-prelabel` | 扫描 → YOLO 预标注 → 校验 → 统计 → 总览 → 报告 | 有历史权重，先批量出伪标签 |
| `vlm-bootstrap` | VLM 伪标签 → 校验 → 总览 → 报告 | 冷启动、没有可用模型 |
| `audit-labels` | 分布图 → 叠框 → 总览 → 人工 vs 自动 → 报告 → 快照 → 审计事件 | 标注质量体检与交付 |
| `dataset-audit` | 扫描 → 校验 → 建版本 → 划分 → 统计 | 数据入库前的体检 |
| `train-from-labels` | 训练 → 导出 ONNX → 评估 | 从标注到可部署模型 |
| `agent-plan` | 自然语言 → 工作流草案（**自动装进工作流目录**，可立即运行） | `text` | 可校验的工作流 YAML + 已安装的工作流 |
| `hello` | 回显 → 写文件 → 校验产物 | 验证引擎与产物链路 |

---

## 4. 设计要点

1. **Skill 是唯一真相源**：一份 manifest 同时供工作流编译器校验、Web 表单渲染、Agent 工具调用、CLI 文档使用。
   加能力不用改引擎/UI/CLI。**能力不够时扩展 Skill，不要把需求退回给用户**——详见
   [Skill 开发契约 §0](docs/skill-spec.md)。2. **工作流是一等公民**：YAML + `${}` 表达式 + 端口类型校验 + 环检测；支持并发、`when`、`foreach`（含并发）、`retry`、`timeout`、`continue_on_error`。
3. **断点续跑**：每步记录 `input_hash`，输入指纹未变则复用（`cached`），失败步骤重跑，已成功步骤不重算。
4. **产物可寻址**：所有落盘文件登记为 Artifact（kind/path/sha256/size），报告与 UI 都能溯源到"哪次运行、哪个模型、什么参数"。
5. **Agent 不越权**：只输出可校验的结构化结果（WorkflowSpec / IssueList），生成后必须过编译器；无 key 时自动降级为模板规划 + 规则审阅。
6. **离线优先**：无网络、无 GPU、无 API key 也能跑通主流程（mock 后端 / 规则审阅），有则自动用真模型/真 LLM。
7. **项目即隔离边界**：数据集与模型物理隔离在 `projects/<id>/`，运行按项目归属；工作流与模型配置平台共享，避免每个项目重复配。
8. **聊天即入口**：底部常驻助手把「一句话」变成工作流运行或流程草案，生成物默认不落盘，需要收藏再显式保存。

细节见 [ARCHITECTURE.md](ARCHITECTURE.md)、[Skill 开发契约](docs/skill-spec.md)、[工作流 DSL](docs/workflow-spec.md)。

---

## 5. 目录

```
visionagent/
├─ src/visionagent/
│  ├─ kernel/     # 契约、注册表、上下文、产物、表达式、配置、日志（不含业务）
│  ├─ shared/     # 标签/图片/几何/绘制等跨 skill 纯工具
│  ├─ workflow/   # 编译、执行、状态、断点续跑
│  ├─ skills/     # 能力包：dataset/label/autolabel_*/viz/train/export/convert/eval/log/agent
│  ├─ agent/      # LLM 适配、planner、reviewer、工具 schema
│  ├─ server/     # FastAPI + 原生前端控制台
│  └─ cli.py      # va 命令
├─ config/
│  ├─ platform.yaml        # 路径/并发/provider
│  ├─ providers.yaml       # 模型连接信息（不含密钥）
│  ├─ local.yaml           # 本机密钥覆盖层（gitignore）
│  └─ workflows/*.yaml     # 内置工作流
├─ tests/  tools/  runs/(gitignore)  data/(gitignore)
```

运行时数据：`runs/`（每次运行的产物）、`projects/<id>/`（项目隔离的数据集与模型）、`config/local.yaml`（本机密钥）。

---

## 6. 模型配置（大模型 / 视觉模型）

**不用改文件**：打开控制台 → 左侧「模型」页 → 编辑/新增 → 测试连接 → 保存即生效。

| 内容 | 位置 | 入库 |
|---|---|---|
| 连接信息（base_url / model / …） | `config/providers.yaml` | 是（无密钥） |
| API Key | `config/local.yaml`（`.gitignore`） | 否 |

```powershell
va providers list                  # 看所有 provider、密钥状态、默认项
va providers test example          # 真发一次请求验证
va providers models example        # 拉取网关模型列表
va providers set-default deepseek  # 切默认
va providers set-key deepseek      # 交互式写密钥（不回显）
```

本机已预置：`example`（默认，DeepSeek V4.1 Flash 网关，支持图片）、`deepseek`（官方接口待填 key）、`local`（Ollama）、`mock`（离线兜底）。

HTTP 接口：`GET/POST /api/providers`、`DELETE /api/providers/{name}`、`POST /api/providers/{name}/test|default`、`GET /api/providers/{name}/models`。
密钥只以 `masked_key` 返回，接口与日志都不回传明文。

- 没有可用 key 时用 `mock`：流程能跑通但结果无意义（`summary.mock=true` 会标明）。
- 本地 Ollama（`qwen2.5vl` / `llava`）也支持，适合内网。
- 工作流里的 `model` 输入不再弹目录树：统一使用 **模型库** `data/models/`，表单里可搜索已有模型，或点「上传」把本地 `.pt/.onnx/.engine` 收进该目录并自动回填路径。
- Ultralytics 托管 VLM：在 `config/local.yaml` 写入 `ultralytics_api_key: ul_...`（或设环境变量 `ULTRALYTICS_API_KEY`），即可用 `autolabel.ultralytics` 调 `vlm-2b` / `vlm-4b` 做零样本标注；共享接口限速 20 次/分钟，技能默认按 18 次/分钟节流并重试 429。
- 详细说明见 [docs/manual.md](docs/manual.md) 第 8 节。

---

## 7. 已知边界（v0.1）

- 工作流并发是**线程级**（适配推理/网络 IO）；训练走子进程；没有分布式执行器。
- `eval.detect` 是简化版 COCO 评估（101 点插值，十阈值平均），不是 pycocotools 的严格实现。
- VLM 自动标注的框精度依赖模型能力，建议"VLM 粗标 → 人工复核 → YOLO 精标"两段式。
- 单机单用户、无鉴权，只监听 127.0.0.1；不要直接暴露公网。
- CPU 训练很慢，真实训练建议配 GPU；无 GPU 时用 `backend: mock` 验证流程。

---

## 8. 测试

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
```

- `tests/unit/`：内核、表达式、标签库、工作流引擎、各 skill 模块
- `tests/e2e/`：演示数据 → 预标注 → 校验 → 可视化 → 报告 全链路

---

## 9. Roadmap

- v0.2：跨 run 内容寻址缓存、SQLite 运行索引、工作流版本迁移、多人项目隔离
- v0.3：主动学习闭环（低置信度 → 人工复核 → 增量训练）、VLM 复核与 YOLO 蒸馏
- v1.0：分布式执行器、标注平台双向同步、权限与审计
