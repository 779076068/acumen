# 验收报告（v0.1 首版 · UI v0.2）

日期：2026-11-25 · 仓库：`D:\visionagent` · 版本：0.1.0（控制台 v0.2）

---

## 1. 交付概览

| 项 | 数量 / 结果 |
|---|---|
| Skill（能力原子） | **31 个**，覆盖 dataset / label / autolabel / viz / train / export / convert / eval / log / agent / core |
| 内置工作流 | **7 个**，全部通过 `va workflows validate`（生成物默认不落盘，可显式安装） |
| Python 代码 | 88 个文件 / 21,201 行（`src/`） |
| 测试 | 29 个文件 / 6,229 行；**325 passed, 1 skipped**（跳过的 1 条是需真实权重的训练冒烟，用 `VA_RUN_REAL_TRAIN=1` 开启） |
| Web 控制台 | FastAPI + 原生 JS/CSS（无 npm、无 CDN），5 个视图 + 设置面板，双主题 + 动效，静态资源 309 KB（含 2 张 Hero 背景） |
| 端到端链路 | 3 条 e2e 全绿：预标注链路、Agent 规划训练链路、VLM 伪标签链路 |

```
$ pytest tests --tb=no
325 passed, 1 skipped, 1 warning in 22.62s
```

---

## 2. 架构落地情况

| 设计承诺 | 实现证据 |
|---|---|
| **Workflow 为一等公民** | `workflow/` 编译器（端口/引用/环校验）+ 执行器（并发、`when`、`foreach`、`retry`、`timeout`、`continue_on_error`、断点续跑）+ `runs/<id>/` 全量落盘 |
| **一切能力皆 Skill** | 29 个 skill 统一 manifest；同一份 schema 驱动 CLI 文档、Web 表单、Agent 工具、编译器校验 |
| **产物可寻址** | `Artifact(kind/path/sha256/size/run_id/step_id)`；`artifacts.jsonl` 索引；UI 可直接预览/下载/浏览目录 |
| **Agent 为辅** | `agent/planner.py` 生成 WorkflowSpec（LLM + 编译器修复循环 ≤3 轮；无 LLM 时模板降级）；`agent/reviewer.py` 规则审阅（可选 VLM 抽样）；`agent/explain.py` 失败归因；全部以 `agent.*` skill 暴露 |
| **离线优先** | 无网络/无 GPU/无 API key 全链路可跑：YOLO `backend=mock`、VLM `provider=mock`、训练/导出 `backend=mock`、审阅走规则 |
| **模型可配置** | 控制台「模型」页 + `/api/providers` 增删改查 + 连通性测试 + 模型列表；已预置本机 DeepSeek 网关（`example`，默认）与官方 `deepseek` 模板；密钥写 `config/local.yaml`（gitignore），接口只回 `masked_key` |
| **安全边界** | 表达式白名单 AST（无 eval）；文件接口路径穿越返回 403（已测 `../../Windows/win.ini`、绝对路径）；密钥只读环境变量、快照过滤 KEY/TOKEN/SECRET |

---

## 3. 已验证的六条业务链路

| # | 链路 | 命令 | 结果 |
|---|---|---|---|
| 1 | 已有 YOLO 预标注 → 体检 → 统计 → 总览 → 报告 | `va run quick-prelabel -i images=data\demo\images -p backend=mock` | 6/6 步成功，7 个产物，465 ms |
| 2 | 标注体检（含审计事件与环境快照） | `va run audit-labels -i images=... -i labels=...` | 7 步成功，报告 71 KB，4 条问题 |
| 3 | 数据集聚库 → 划分 → 体检 → 统计 | `va run dataset-audit -i images=... -i labels=...` | 5 步成功，train=6/val=2 |
| 4 | 训练 → 导出 → 评估（mock） | `va run train-from-labels -i dataset=<数据集目录> -p backend=mock` | 3 步成功（评估按需跳过） |
| 5 | VLM 冷启动伪标签 → 体检 → 总览 → 报告（**真实 DeepSeek 网关**） | `va run vlm-bootstrap -i images=... -i "classes=[circle,rect,triangle]" -p max_images=2` | 4 步成功，2 图/4 框，`provider=example` `mock=false`，3.7s，类别表与标签 id 一致 |
| 6 | 自然语言 → 工作流 → 执行 | `va plan "用已有 YOLO 模型给图片做预标注并出报告" --save x.yaml` → `va run x.yaml -i images=... -p backend=mock` | 4 步成功（scan→yolo→validate→report） |
| 14 | 接入本地 Qwen3-VL（one-api 网关）做 VLM 标注 | POST /api/providers（local-vlm）→ /test → a run vlm-bootstrap -p provider_name=local-vlm | 204ms 连通、13 个模型可选；2 张图 4 个框、962 tokens、mock=false；产物 5 列且过 ultralytics erify_image_label 校验 |
| 7 | 模型配置 → 连通性验证 → 真实调用 | 控制台「模型」页 / `va providers test example` → `POST /api/providers/example/test` | `ok=true`，633~1391ms，返回 `model=deepseek-flash`；VLM 标注走同一份配置 |
| 8 | 常驻助手：一句话跑工作流 | `POST /api/agent/chat {"message":"跑 quick-prelabel，图片在 ...，没有权重先用 mock"}` | 1.1s 内启动运行，`params.backend=mock`（模型误填 `model=mock` 会被纠正），运行 6/6 成功 |
| 9 | 常驻助手：状态 / 失败归因 / 清单 | `"上次运行怎么样"` / `"刚才那次为什么失败"` / `"有哪些工作流"` | 24ms / 71ms / 39ms，规则路由直查真实状态，不经过模型 |
| 10 | Agent 生成工作流 → 自动装进平台 → 直接运行 | `va run agent-plan -i "text=用 VLM 给图片打伪标签并出体检报告"` → `va run vlm-pseudo-label-and-report -i images=... -i "classes=[...]"` | 生成 9 步、编译校验通过，显式 `install=true` 时写入 `config/workflows/`，随后 9 步全成功（8 图 11 框 3 类，报告 84.7KB） |
| 11 | 项目隔离：一个项目多数据集/多模型 | `POST /api/projects` → `POST /api/projects/{id}/assets` ×2 → `POST /api/runs {project}` | 数据集 8 图/3 类复制进 `projects/p-cf46f2/datasets/demo-v1`，模型入 `models/demo-best`；另一项目看不到这些资产；运行 `project=p-cf46f2` 且可按项目过滤 |
| 12 | 工作流管理：删除（内置保护） | `DELETE /api/workflows/{name}`；内置需 `force=true` | 自定义流程直接删；内置流程返回 409 并提示；删除后列表立即刷新 |
| 13 | 上传数据集 → 浏览器标注 → YOLO 落盘 | 6 张图 + 1 个 zip（4 张）上传；拖拽 3 张图的框；读回 labels | 10 张图入库、3 张标注 7 个框、`labels/*.txt` 为标准 YOLO 格式，类别 3 类 |

> 规则审阅、断点续跑（`--resume`）、取消、并行步骤、foreach 并发均在单测与 e2e 中覆盖。

---

## 4. 控制台（UI v0.2）

启动：`va serve --port 8770` → http://127.0.0.1:8770

- **概览**：Hero 品牌区、KPI、最近运行、Provider/环境、**能力地图**（按类别分布）、**最近产物**（自动取最近一次有图片的成功运行）
- **技能目录**：按 category 分组的卡片，支持搜索/过滤；点开显示端口、JSON Schema 参数表单与试跑
- **工作流**：列表 + 步骤表（依赖/条件/重试/超时/容错）+ 按 `inputs` 自动渲染的运行表单 + YAML 源码
- **运行监控**：步骤时间线（耗时、重试、指标、错误）、增量事件流、产物网格（图片缩略图 / 目录浏览 / 下载）、取消与删除
- **素材浏览**：目录 + 图片墙，路径可回填到运行表单
- **设置**：顶栏齿轮打开，三选一切换「明亮 / 暗黑 / 跟随系统」，另有动效开关；顶栏另有日月图标一键切换，偏好持久化在本浏览器
- **三层信息架构**：登录 → 项目启动器 → 工作台；左侧导航只放项目内功能（概览 / 数据与模型 / 技能目录 / 工作流 / 运行监控 / 设置）；模型配置与用户管理收进「设置」子页面
- **账号与角色**：管理员 / 操作员两级；PBKDF2 密码哈希 + HMAC 签名会话 cookie；后端中间件强制鉴权与写权限，操作员只能读与运行；不能删除/禁用最后一个管理员或自己
- **布局验收**：`tools/layout_check.py` 覆盖 8 个视图 × 4 个宽度（1440/1180/960/560），断言无横向溢出、内容不被底部聊天框遮挡、无非预期文字截断 —— 当前 32 项全绿
- **交付包**：a deliver <run_id> 或运行详情页按钮，把一次运行汇总成单文件 HTML（数据/类别/指标/配方/逐步记录/样例图/产物 sha256/复现命令），离线可开、可打印，用于验收与审厂留档
- **删除安全**：数据集/模型删除默认进项目 .trash/（同盘 rename，瞬时且不占额外空间），可一键恢复；只有「彻底删除」才从磁盘抹除
- **数据集合并**：同项目多数据集一键合并（类别并集 + 索引重映射 + 同名加前缀 + 硬链接零拷贝 + merge_manifest 可追溯），支持预演
- **数据集上传与标注**：浏览器直接上传图片/zip（自动建 `images/ labels/ classes.txt`），内置 YOLO 目标检测标注器（**交互对齐 LabelImg**：拖拽画框、8 手柄/边框热区缩放、**框不越出图片（前后端双重夹紧）**、**最大化沉浸模式（F）**、双击改类、Ctrl+Z/Y 撤销重做、Ctrl+C/V/D 复制粘贴、方向键微调、A/D 切图、Ctrl+滚轮缩放、H 快捷键帮助；自动保存 YOLO txt）
- **项目**：一个项目管多个数据集 / 多个模型（`projects/<id>/datasets|models` 物理隔离），支持导入（复制）、删除、编辑、按名确认删除项目；运行按项目归属并可在项目页查看
- **模型**：Provider 卡片（类型、模型、接口地址、密钥状态与掩码）、新增/编辑弹窗、测试连接、拉取模型列表、设为默认、删除；密钥保存到 `config/local.yaml`，接口只回 `masked_key`
- **常驻助手**：底部固定输入框（`Ctrl+K` 聚焦）+ 右侧对话抽屉；「跑/执行」走 LLM 抽参数后启动运行，「状态/失败原因/清单」走规则路由（毫秒级、不编造），「描述流程」生成草案并可保存；动作以卡片呈现（run_id 跳转、YAML 展开、诊断建议）
- **使用说明书**：左侧导航「使用说明」、顶栏 **?**、设置面板「打开手册」三处入口；也可直接访问 `/manual`。手册页自带目录、代码复制、打印/存 PDF、明暗切换，源文件 `docs/manual.md`，由 `tools/build_manual.py` 生成，`--check` 保证不漂移

视觉与交互规范见 [ui-design.md](ui-design.md)（token、动效曲线、组件清单、可访问性自检）。

- **双主题**：亮/暗两套 token 同源，首屏内联脚本先落主题避免闪屏；`?theme=light|dark` 可直接指定
- **动效**：视图入场、卡片错峰上浮、悬停抬升、按钮扫光、骨架微光、运行中脉冲、Hero 光斑漂移；尊重 `prefers-reduced-motion`，设置可关
- **响应式**：1180 / 960 / 560 三档断点，430px 下无横向溢出（`tools/ui_probe.py` 可回归）
- **品牌素材**：Hero 背景由 `text-to-image`（Seedream 5.0）生成，裁切压缩到 1920×760（暗 100KB / 亮 57KB）

![控制台首页（暗色）](shots/overview-dark.png)
![控制台首页（亮色）](shots/overview-light.png)
![启动器（先选项目）](shots/launcher-light.png)
![数据与模型](shots/data-light.png)
![常驻助手](shots/chat-light.png)
![设置 · 模型与 API](shots/settings-models-light.png)
![运行监控（亮色）](shots/run-light.png)
![技能详情弹窗](shots/skill-modal-light.png)
![设置：明暗切换](shots/settings-light.png)
![移动端](shots/mobile-light.png)
![产物报告](shots/report.png)

---

## 5. 分工与集成记录

| 模块 | 承接方 | 产物 |
|---|---|---|
| 内核、工作流引擎、CLI、标签库、LLM 适配 | 主 agent（lead） | `kernel/` `workflow/` `shared/` `agent/llm.py` `cli.py` |
| 数据集 & 标签（9 skill） | 子 agent `dataset-label` | `skills/dataset` `skills/label` |
| YOLO 自动标注 | 子 agent `yolo-autolabel` | `skills/autolabel_yolo` |
| 可视化 & 日志（8 skill） | 子 agent `viz-log` | `skills/viz` `skills/log` |
| VLM 自动标注 | 子 agent `vlm-autolabel` | `skills/autolabel_vlm` |
| 训练/导出/转换/评估（5 skill） | 子 agent `train-export` | `skills/train` `export` `convert` `eval` |
| Web 控制台 & API | 子 agent `web-console` | `server/` |
| Agent 规划/审阅/解释（3 skill） | 子 agent `agent-layer` | `agent/planner.py` `reviewer.py` `tools.py` `skills/agent` |

集成阶段修复的问题（都已回归到测试）：

1. **图片集合语义缺失**：`dataset.scan` 输出的是去重后的记录列表，下游却按目录解析 → 新增 `image_set` 端口类型 + `shared/images.resolve_images()`（支持目录/清单/路径列表），打通 scan → autolabel/viz/validate。
2. **端口类型漂移**：`dataset.ingest/split` 输出 `dir` 而 `train.yolo` 期望 `dataset`；训练/导出 `model` 输出声明为 `file` 导致规划链路断链 → 统一为 `dataset` / `model`。
3. **模板规划退化**：无 LLM 时只拼出「校验 → 报告」，漏掉 YOLO/训练 → 关键词模板按规范顺序补齐 `scan/ingest/split` 与 `backend` 参数透出。
4. **半成品文件**：`viz/report.py` 一处缩进损坏（并行编辑中断）导致注册表整体加载失败 → 修复后 29 个 skill 全部可发现。
5. **UI 目录产物误报**：目录类 artifact 显示「文件缺失」→ 改为「浏览目录」（跳 `/api/fs`）。

---

## 6. 已知限制

- **真实权重未验证精度**：环境无网络、仓库无 COCO 权重；YOLO 真推理链路用「离线随机初始化模型」验证过（缓存命中、每图框数、预览输出），但没有 mAP 数字。
- **CPU only**：真实训练很慢；`train.yolo` 默认 `device=auto`（无 CUDA 则 cpu），演示/测试用 `backend=mock`。
- **`eval.detect` 是简化版 COCO 评估**（101 点插值、十阈值平均），与 pycocotools 有差异。
- **VLM 框精度依赖模型**：mock 只保证流程与解析正确；真实 VLM 建议「粗标 + 人工复核」。
- **并发是线程级**：适配推理/网络 IO；训练走子进程；没有分布式执行器。
- **单机单用户**：无鉴权，只监听 127.0.0.1，不要暴露公网。

---

## 7. 下一步（v0.2 建议）

1. 跨 run 内容寻址缓存（同图同参数不重复推理）与 SQLite 运行索引。
2. 标注前端（Canvas 复核界面）与「低置信度 → 人工复核 → 再训练」主动学习闭环。
3. `eval.detect` 对齐 pycocotools；训练曲线在前端用 SVG 复现（目前用 results.csv）。
4. 工作流版本迁移与模板市场（把 7 个内置流程做成可参数化的「配方」）。
5. 多机执行器（队列 + worker 注册），保持 Skill 契约不变。
