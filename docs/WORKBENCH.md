# VisionAgent 工作台优化

## v0.9 · 视觉与设计系统重构（2026-12-03）

对控制台做了一轮完整的设计系统升级，而不是继续叠加样式补丁：

| 批次 | 改动 |
|---|---|
| 设计系统 | 合并原「光晕渐变」与后期「工作台覆盖层」两套竞争样式，重写 `style.css` 为基础 token + 基础组件，新增 `views.css` 承载页面组合；统一控件高度、字号阶梯、8/12px 圆角、语义状态色与双主题对比度 |
| 结构拆分 | 新增 `ui-kit.js`（安全转义、内联图标、时间/体积格式化）、`overview-view.js`、`workflow-view.js`、`asset-view.js`；控制器、路由、标注状态机仍留在 `app.js`，保持无构建、离线可用 |
| 页面重构 | 登录改为品牌叙事 + 表单双栏；概览改为项目上下文条 + 视觉管线示意 + KPI + 最近运行/能力地图；数据页改为项目头 + 资产卡片 + 添加入口 + 紧凑运行列表；工作流改为流程库 + 运行配置 + 节点清单；运行监控强化进度与步骤时间线；设置新增主题预览卡与快捷键区；标注右栏改为内容自适应 |
| 交互修复 | 工作流点击同步 hash、重扫保留当前流程、删除后正确处理空列表；显式 `needs` 依赖进入依赖表；Picker 按文件类型打开并清除字段错误；Provider 切换类型时同步预设地址；模型 Tab 刷新不再回退；项目重命名同步缓存；概览辅助请求失败不再误报离线；事件加载失败与「暂无事件」区分；运行详情签名补齐耗时/输出/警告 |
| 可访问性 | 跳过导航链接、移动端抽屉 `inert` + 焦点回收、桌面侧栏可收起、弹窗/选择器/预览焦点循环、运行与数据 Tabs 方向键、主题 Radio 方向键、状态语义色分离、`forced-colors` 兜底、标注框双色描边 |
| 助手任务化 | 新增 `server/tasks.py`：识别「用某模型跑某数据集 + 另存为」的复合请求，确定性地编排「标注 → 校验 → 另存数据集 → 报告」四步工作流并执行；运行结束后自动把结果发布为项目数据集、写 `task.json` 并回填报告链接。生成的流程与助手草案都会自动保存到 `config/workflows/`（同名不覆盖，内容一致时复用）。修复了「跑完」被误判为查状态、数据集名互相包含时选错、`allow_run=false` 仍执行等边界 |
| 模型库 | `model` 输入改为固定模型库 `data/models/`：支持表单直接上传 `.pt/.onnx/.engine`（自动去重、2GB 上限、写权限校验），已上传模型在输入框内可搜索选择并回填绝对路径，不再浏览项目/运行目录 |
| 托管 VLM 标注 | 新增 `autolabel.ultralytics`：调用 Ultralytics Platform `vlm-2b` / `vlm-4b` 做零样本标注，按 18 次/分钟节流、429/5xx 重试、坐标归一化与类别映射，输出 YOLO 标签/预览/摘要；「一句话任务」可自动选择该技能并发布数据集 |
| 字体与排版 | 内嵌 `VisionAgent Sans`（Noto Sans SC 子集，GB2312 + 界面用字，1.8MB woff2，SIL OFL）；中文标题取消负字距改用 `text-wrap: balance`；禁用伪粗体、数字等宽；说明书页同步换字体并把旧的紫罗兰配色统一到控制台青绿 token；新增 `tools/build_font.py` 与逐字覆盖测试 |
| 字号放大 | 整体字号阶梯上调约 1px：正文 14→16、控件 14–15、元数据 13、小标签 12；控件高度 38–40px；侧栏 256px 以容纳更大的导航文字。验收覆盖 430px 无横向溢出 |
| 品牌色切换 | 整体改为Acumen红：主按钮/选中态/链接/Logo 用 `#b3121f`（浅）/`#c8102e`（深），背景转中性偏暖；错误态改用更亮的一档红并始终配图标文字；`--focus` 保持蓝色以区别于输入框错误红边；KPI 强调卡改为中性底 + 红数字，避免被读成告警；项目标识点统一用品牌色 |
| 运行计时实时化 | 「总耗时」与每个步骤的时长改为前端秒表：按 `started_at` 每 200ms 刷新，运行中的数字为蓝色并在跑完后冻结；未开始的步骤显示 `—`。运行列表、详情头部、KPI 卡三处共用同一套 `clockSpan` + ticker，只改文本节点不重绘 DOM；离开运行页或轮询停止时自动清理定时器 |
| 大图上传保护 | 托管 VLM 对请求体有上限，超过 3.5MB 的图片先等比缩到 2048px 的 JPEG 再上传，遇到 413 再降一档重试；此前单张 6.4MB 图片会让整批标注失败 |
| 数据集自动发布 | 工作流直接运行时，`dataset.ingest` 只写进运行目录，项目里看不到成品。现在 `ServerState` 在运行结束后统一把数据集发布到 `projects/<pid>/datasets/`（名字取 `save_as`/`name`，重名自动加后缀），并把结果写进 run.json 与运行详情；任务链路复用同一份发布结果，不再重复导入 |
| 打包只收标注过的图 | `dataset.ingest` 原来把传入目录里所有图片都打包，导致 `max_images=2` 也生成 194 张图的数据集；现在默认只收「有标签文件」的图，新增 `include_unlabeled` 显式放行，`include_empty` 只管「标注过但没有框」的负样本 |
| 再运行 | 运行详情新增「再运行」：按该次运行的输入与参数起一个新运行，先校验输入路径是否还在，不存在会直接给出可读提示 |
| 工作流分组 | 工作流支持 `group` 字段（YAML 顶层），列表按分组归类并显示计数，顶部有分组筛选胶囊；搜索同时匹配分组名 |
| 整盘导入模型 | 导入模型的路径选择器新增「全局」：列出盘符、浏览任意本机目录、只显示模型文件，仅管理员可用（`/api/models/browse`、`/api/models/drives`） |
| 宽屏留白 | 内容容器 1720 → 2240px，启动器 1180 → 1360px，设置页 960 → 1120px；2K/4K 屏不再出现夸张的两侧空白 |
| 单步执行（替代试跑） | 技能目录里的「单步试跑」改为正式的**单步执行**：输入作为工作流输入声明后写入 run.json，运行记录带 `skill` 字段，可按技能筛选；技能详情新增「最近执行」，支持**用这次参数再执行**与跳转运行。运行详情里单步执行会标 `单步执行 · <skill>` 徽标。修复了执行器覆盖 run.json 丢掉 `skill` 的问题 |
| 数据集编辑与版本 | 数据集支持**追加图片**（可同时带标签目录）与**删除图片**；每次改动前自动快照成新版本（图片硬链接，几乎不占空间，标签真实复制），删除的图片移入 `.trash/<时间戳>/` 而不是物理删除；「历史版本」可把任一旧版本回滚成新版本，当前版本不受影响。版本号按 `-v2/-v3` 递增并在界面标 `v1/v2/v3` |
| 移除文件素材页 | 「文件素材」与表单里的「浏览」、整盘导入功能重复，已删除该页面与导航项；`/api/fs` 接口保留给路径选择器使用 |
| 字号可缩放 | 设置 → 外观新增「字体大小」四档（92% / 100% / 108% / 116%）：207 处字号改为 `calc(Npx * var(--fs))`，`font` 简写全部拆成 longhand；只缩放字号不动间距与控件高度。虚拟列表行高同步缩放，避免放大后文字被行高裁掉。偏好存本浏览器，首屏脚本先落 `--fs` 防跳变；支持 `?fs=` 一次性预览，且不会覆盖用户之后的选择 |
| 品牌重塑 | 产品改名 **Acumen**（敏锐的洞察）；文生图产出四版图标候选，选定「字母 A + 准星横线 + 中心点」造型，按几何重绘为矢量 SVG，替换侧栏、启动器、登录页、说明书与 favicon。品牌名收敛到 `src/visionagent/brand.py`，报告与交付包署名不再硬编码；旧名仅保留在包名/CLI/环境变量等技术标识中 |
| 图标矢量重绘 | 位图在 24–38px 会糊成灰块，改为矢量真源：`acumen-mark.svg`（线宽 3.4，≥48px）与 `acumen-mark-small.svg`（线宽 4.6，≤38px）两档光学尺寸；PNG 仅作 apple-touch-icon 与旧浏览器兜底，由 `tools/build_brand.py` 派生并校验 |
| 选择器回归修复 | 删除「文件素材」页时连带删掉了 `crumbsHtml`，但路径选择器仍在调用它，点「浏览」会抛 `crumbsHtml is not defined`。已补回并按模式生成面包屑（磁盘模式用 Windows 反斜杠、项目模式用 POSIX 斜杠），弹窗副标题随模式切换；磁盘模式标签由「整台电脑」改为「全局」。新增 `tests/unit/test_frontend_symbols.py` 静态守卫：调用的函数必须存在、模块间不得导出重名，并把这套交互纳入浏览器验收 |
| 验收工具 | `verify_workbench.py` 新增工作流依赖与 URL、Provider 预设、模型 Tab、操作员项目设置、无项目设置入口、7 页 × 双主题 + 430px 移动端截图；`ui_probe.py` 增加本机 Edge renderer 兼容参数 |

验收结果：

| 检查项 | 结果 |
|---|---|
| Python 测试 | 全量通过（400 passed / 2 skipped） |
| 浏览器主链路 | `audit-labels` 7/7 步、9 个产物、交付包 122,075 字节，可离线打开 |
| 规模回归 | 1,100 条运行与 1,100 张图片的分页与 DOM 虚拟化通过 |
| 前端契约 | 工作流 `needs` 依赖、hash 同步、Provider 预设、模型 Tab、操作员权限、无项目设置入口全部通过 |
| 一句话任务 | 「用 yolo26s 跑 demo-dataset，另存为 demo-dataset-autolab」真实执行：4/4 步、194 张图、80 类、46 框、43.8s；自动发布数据集 `demo-dataset-autolab` 并生成 HTML 报告 |
| 视觉回归 | 7 个页面 × 明暗 × 1600/1920，加 430px 移动端，无主区横向溢出 |

截图见 [workbench-v19](shots/workbench-v19)；视觉规范见 [ui-design.md](ui-design.md)。

---

## v0.8（2026-12-02）

日期为 2026-12-02（北京时间）。本地源码来自随附的 2026-12-02 源码快照。控制台静态资源版本为 0.8.0，平台包版本为 0.1.0。

## 实施批次

| 批次 | 改动 | 原因 |
|---|---|---|
| 项目与权限 | 概览、运行列表、交付包和助手按项目取数。登录后恢复仍有效的项目及原目标路由。切项目时清理运行、文件、表单和助手状态。操作员可查看标注及运行，写入与管理入口按角色显示。 | 避免把其他项目的上次运行或迟到响应带入当前界面。让入口权限与后端一致。 |
| 界面与交互 | 重排主导航和工具分组。数据集可预填 `audit-labels`。Skill 可按端口类型筛选。标注增加快捷键与保存提示、虚拟缩略图和切图前保存。运行监控增加虚拟列表、实时进度、分区详情和交付包列表。助手改为抽屉。浅色与深色各自调整分隔、画布与进度样式。 | 让日常路径更短，并按工作场景组织信息。 |
| 工程与兼容 | 把字段校验、虚拟列表和运行进度从控制器拆为原生模块。增加静态 JS 语法自检。CLI 按输出编码降级显示状态，服务绑定本机 IPv4 回环地址。交付包生成后原子替换固定下载文件。 | 支持原有离线启动路径，避免 GBK 输出中断和下载到写入一半的文件。 |

用户指出的权限不一致、交付包列表缺失、项目切换残留和 GBK 崩溃均已处理。Skill 搜索、标注快捷键帮助、步骤「复用缓存」与助手降级提示在快照中已有实现，此次补齐筛选、位置和易读性。另修复了三个问题：助手规则在无运行记录时丢掉具体答复，切图与自动保存并发时可能读取旧状态，从其他目录启动时相对配置路径未按 `--home` 解析。

## 兼容与范围

- 原有接口、hash 路由和 `va_session` 鉴权继续工作。运行列表新增可选的 `offset`、`delivery_only`，Skill 试跑新增可选的 `project`。已有运行详情可返回已生成交付包的元数据。
- 产物目录和哈希写入沿用既有路径。交付包列表按项目展示各次运行的最新 HTML，同一次运行以前生成的版本暂未加入版本浏览。
- 页面控制器继续渐进拆分。全仓格式化、完整 TypeScript 迁移、工作流引擎重写和更换运行索引均留待有独立需求时评估。
- 源码快照只包含合成数据。验证使用本机临时项目、示例图片与 mock 环境。

## 验证入口

适用环境为 Python 开发环境、本机 Edge 与支持回环的终端：

```powershell
python -m pytest tests/unit -q
python tools/dev_check.py --quick
python tools/verify_workbench.py --shots docs/shots/workbench-v19
```

浏览器脚本实际操作登录、选择项目、打开和保存标注、提交 `audit-labels`、查看事件与产物、下载并通过本地文件打开交付包。它同时检查规则助手、操作员入口、实时并行步骤、图片分页与虚拟列表。所有项目、账号与运行数据使用临时目录。

## 本次验收结果

| 检查项 | 结果 |
|---|---|
| Python 测试 | 完整测试集 340 通过、3 跳过，其中单测 337 通过。跳过项对应本机符号链接权限、真实训练权重和可选 Ultralytics 依赖。 |
| 浏览器主链路 | 本机 Edge 实际登录、打开样例、画框并在切图后读回标签。字段错误可就地纠正。运行 `20261202-175508-audit-labels-6894` 到达 7/7 步，6 步成功、1 步按条件跳过，生成 9 个产物。 |
| 离线交付 | 生成 122,103 字节的单文件 HTML，按项目从交付包列表直接访问，通过 `file:` 打开并检查所有内嵌图片。产物清单含 SHA-256。 |
| 交互回归 | 两个并行步骤同时显示，进度从 0/2 更新至 2/2。用 1,100 条运行、1,100 张图片检查分页和 DOM 虚拟化。切项目后查询正确，操作员以只读方式查看标注。 |
| 离线安装与自检 | 在临时虚拟环境用 `pip install --no-index --no-build-isolation --no-deps -e` 安装。GBK 下的 `va skills list` 和 `va run hello` 均成功。输出落在指定 `--home`，31 个 Skill、8 个工作流、JS 语法和手册一致性检查通过。 |
| 截图 | 检查 20 张 PNG 的实际像素尺寸、页面内容和主题。两种尺寸下的截图页面均未检测到主内容水平溢出。 |

## 截图

当前品牌（Acumen）下的 7 个页面 × 明暗 × 1600/1920，加 430px 移动端，共 38 张：

| 页面 | 浅色 1600×1000 | 深色 1600×1000 | 浅色 1920×1080 | 深色 1920×1080 | 430px |
|---|---|---|---|---|---|
| 概览 | [查看](shots/workbench-v19/overview-light-1600x1000.png) | [查看](shots/workbench-v19/overview-dark-1600x1000.png) | [查看](shots/workbench-v19/overview-light-1920x1080.png) | [查看](shots/workbench-v19/overview-dark-1920x1080.png) | [查看](shots/workbench-v19/overview-light-430x900.png) |
| 数据与模型 | [查看](shots/workbench-v19/data-light-1600x1000.png) | [查看](shots/workbench-v19/data-dark-1600x1000.png) | [查看](shots/workbench-v19/data-light-1920x1080.png) | [查看](shots/workbench-v19/data-dark-1920x1080.png) | [查看](shots/workbench-v19/data-light-430x900.png) |
| 标注器 | [查看](shots/workbench-v19/annotate-light-1600x1000.png) | [查看](shots/workbench-v19/annotate-dark-1600x1000.png) | [查看](shots/workbench-v19/annotate-light-1920x1080.png) | [查看](shots/workbench-v19/annotate-dark-1920x1080.png) | — |
| 运行监控 | [查看](shots/workbench-v19/runs-light-1600x1000.png) | [查看](shots/workbench-v19/runs-dark-1600x1000.png) | [查看](shots/workbench-v19/runs-light-1920x1080.png) | [查看](shots/workbench-v19/runs-dark-1920x1080.png) | [查看](shots/workbench-v19/runs-light-430x900.png) |
| 工作流 | [查看](shots/workbench-v19/workflows-light-1600x1000.png) | [查看](shots/workbench-v19/workflows-dark-1600x1000.png) | [查看](shots/workbench-v19/workflows-light-1920x1080.png) | [查看](shots/workbench-v19/workflows-dark-1920x1080.png) | [查看](shots/workbench-v19/workflows-light-430x900.png) |
| 技能目录 | [查看](shots/workbench-v19/skills-light-1600x1000.png) | [查看](shots/workbench-v19/skills-dark-1600x1000.png) | [查看](shots/workbench-v19/skills-light-1920x1080.png) | [查看](shots/workbench-v19/skills-dark-1920x1080.png) | — |
| 设置 | [查看](shots/workbench-v19/settings-light-1600x1000.png) | [查看](shots/workbench-v19/settings-dark-1600x1000.png) | [查看](shots/workbench-v19/settings-light-1920x1080.png) | [查看](shots/workbench-v19/settings-dark-1920x1080.png) | [查看](shots/workbench-v19/settings-light-430x900.png) |

品牌与关键界面单独留档：

| 内容 | 截图 |
|---|---|
| 启动器（新标 + 字标） | [查看](shots/v19-acumen-launcher.png) |
| 登录页 | [查看](shots/v19-acumen-login.png) |
| 工作台暗色（侧栏 38px 图标） | [查看](shots/v19-acumen-overview-dark.png) |
| 图标四档尺寸实测 | [查看](shots/v19-logo-check.png) |
| 常驻助手 | [查看](shots/v19-acumen-chat.png) |
| 交付包弹窗 | [查看](shots/v19-acumen-delivery.png) |

