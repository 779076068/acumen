# Acumen 平台使用说明书

> 版本 0.1.0 · 适用于本机部署（Windows / Python 3.11）
> 一句话：**把视觉数据生产拆成可编排的工作流，把每个环节的算法能力拆成可复用的 Skill；Agent 帮你写工作流、审结果、查原因。**

---

## 1. 这是什么

Acumen 是一个**跑在自己电脑上的视觉数据平台**，把「图片 → 标注 → 训练 → 部署」的每一步变成可复用、可单独测试的模块（Skill），再用工作流把它们串起来。

它和"点一下就自动标注"的工具的区别：

| 维度 | 普通标注工具 | Acumen |
|---|---|---|
| 能力边界 | 写死的几个功能 | Skill 可增删，加能力不改引擎和界面 |
| 流程 | 靠人点 | 工作流 YAML 固化，可重跑、可断点续跑 |
| 复现 | 说不清上次怎么做的 | 每次运行留下 `run.json` / 事件流 / 产物指纹 |
| 大模型 | 要么全用，要么没有 | 只在"写流程、审结果、查失败"时用，算账清楚 |

**适合谁**：需要批量出伪标签、做标注质检、训练小模型、把流程固化成可交付脚本的算法/数据工程同学。

**不适合谁**：需要多人协作、权限管理、云端标注众包的团队（这是单机单用户版本，无鉴权，不要暴露公网）。

---

## 2. 五分钟跑通第一个工作流

### 2.1 启动

```powershell
cd visionagent

# 环境自检（Python、依赖、目录、Skill 数量）
.\.venv\Scripts\python.exe -m visionagent.cli doctor

# 启动 Web 控制台
.\.venv\Scripts\python.exe -m visionagent.cli serve --port 8770
```

浏览器打开 <http://127.0.0.1:8770>。

> 也可以把 `.venv\Scripts` 加进 PATH，之后直接用 `va`，例如 `va doctor`、`va serve`。

### 2.2 造一批演示图片（没有素材时）

```powershell
.\.venv\Scripts\python.exe tools\make_demo_dataset.py --out data\demo --images 24
```

生成 `data\demo\images\*.jpg` 和配套真值标签 `data\demo\labels\*.txt`（三类几何图形，便于验证指标）。

### 2.3 跑一次预标注

```powershell
.\.venv\Scripts\python.exe -m visionagent.cli run quick-prelabel `
  -i images=.\data\demo\images `
  -p backend=mock
```

看到 `✅ succeeded` 就成功了。产物在 `runs\<run_id>\`，终端会打印标签、预览图、报告的位置。

> `-p backend=mock` 表示不加载真实权重、用确定性模拟框跑通链路。**有本地权重时去掉这个参数**，见第 8 节。

### 2.4 看结果

- 终端输出的 `report` 是单文件 HTML，双击即可打开；
- 或者打开控制台 → **运行监控** → 点这次运行，右侧能看到步骤时间线、事件流、产物网格（图片可点开大图）。

---

## 3. 四个核心概念

| 概念 | 一句话 | 在哪看 |
|---|---|---|
| **Skill** | 一个能力原子：声明输入/输出端口和参数，做一件事（如"YOLO 批量推理"） | 控制台「技能目录」；`va skills list` |
| **Workflow** | 用 YAML 把 Skill 串成 DAG：`${}` 表达式绑定数据、支持条件/循环/重试/并发 | `config/workflows/*.yaml`；控制台「工作流」 |
| **Run** | 一次执行：输入、参数、每步状态、事件、耗时、产物全部落盘 | `runs/<run_id>/`；控制台「运行监控」 |
| **Artifact** | 可寻址产物：文件/目录 + 类型 + 大小 + sha256，下游按它取数据 | 运行详情「产物」区 |

### 3.1 传数据的约定

- 产物只登记在**本次 run 目录**内，形状是"相对路径 + 类型"；
- Skill 之间不传裸路径，传 Artifact；表达式 `${steps.detect.outputs.labels}` 就是取它；
- 标签目录里 `classes.txt` / `data.yaml` 是类别表，`*.txt` 才是逐图标注（数标签时记得排除）。

### 3.2 断点续跑

```powershell
va run quick-prelabel -i images=... --run-id my-run
va run quick-prelabel -i images=... --run-id my-run --resume
```

第二次会复用"输入指纹没变"的成功步骤（状态显示 `cached`），只重跑失败/未执行的步骤。适合跑到一半断电、或只改了后面某个参数。

---

## 4. Web 控制台导览

### 4.1 三层结构：登录 → 选项目 → 工作台

控制台分成三层，把「账号」「项目」「具体功能」分开：

**第 0 层：登录**

打开平台先登录。账号密码由管理员在「设置 → 用户」里维护；首次启动会自动创建 `admin`，
初始密码写入 `config/initial_admin_password.txt`（登录后请立刻修改）。

![登录](shots/login-light.png)

**第 1 层：启动器（选项目）**

首次登录时，从启动器选项目。再次登录会恢复仍可用的上次项目，并继续打开登录前的工作台链接。启动器卡片显示名称、数据集和模型数量及上次运行，管理员可在这里新建项目。

![启动器](shots/launcher-light.png)

**第 2 层：工作台（选定项目后）**

侧栏主区域是概览、数据与模型、工作流、运行监控。「工具」下可打开技能目录，「管理」下可打开设置和手册。
> 找目录路径不用另开页面：每个输入框旁边的「浏览」就能选目录并回填绝对路径。

| 页面 | 能做什么 |
|---|---|
| **概览** | 当前项目状态、Skill 数量、可用工作流、最近运行、Provider 与目录；「能力地图」按类别看 Skill 分布；「最近产物」展示最近一次有图片的成功运行缩略图 |
| **数据与模型** | 当前项目隔离存放的数据集与模型：导入（复制）、删除、复制路径、看项目运行（见 4.3） |
| **技能目录** | 按类别分组的卡片；可按关键词、类别、输入及输出类型筛选；点开看端口、参数（JSON Schema 自动生成表单），可直接「单步执行」（不走工作流，逐个技能推进） |
| **工作流** | 左侧列表选流程，右侧看步骤表（依赖/条件/重试/超时/容错）、按输入定义自动渲染的运行表单、YAML 源码；填好点「运行工作流」 |
| **运行监控** | 左侧切换运行记录和已生成的交付包；右侧顶部显示完成步数与并行步骤，下方打开结果、步骤、事件、产物、交付包和输入与输出（见 4.5.1） |
| **设置** | 外观、模型与 API、项目、用户、关于（见 4.6） |

顶栏右侧：项目 chip（点击回启动器切换）+ 账号 chip（角色徽章，点开可退出登录）。

### 4.2 账号与角色

两级角色，权限在**后端强制**（中间件 + 路由依赖），前端隐藏按钮只是体验优化：

| 能力 | 管理员 admin | 操作员 operator |
|---|---|---|
| 看概览 / 技能 / 工作流 / 运行 / 文件 | ✅ | ✅ |
| 运行工作流、单步执行 Skill、使用助手 | ✅ | ✅ |
| 查看数据集与标注 | ✅ | ✅ |
| 导入/删除数据集与模型、写入标注与类别 | ✅ | ❌ |
| 取消运行、生成交付包 | ✅ | ✅ |
| 删除运行 | ✅ | ❌ |
| 新建/删除项目 | ✅ | ❌ |
| 改模型 Provider 与密钥 | ✅ | ❌ |
| 保存/删除工作流 | ✅ | ❌ |
| 用户管理（增删改、重置密码） | ✅ | ❌ |

- 用户存 `config/users.json`（只存 PBKDF2 哈希，文件已 gitignore）；
- 会话是 HMAC 签名 cookie（`va_session`，HttpOnly，7 天），密钥在 `config/session_secret`；
- 禁用账号立即失效；不能删除/禁用最后一个管理员，也不能禁用或删除自己；
- 管理员在「设置 → 用户」新建账号、改角色、重置密码、禁用/删除。

> 单机自用可以关认证：启动时设 `VISIONAGENT_AUTH=off`（或在 `config/platform.yaml` 写 `auth: {enabled: false}`），
> 此时所有请求按本机管理员处理。

### 4.3 数据与模型（项目内隔离）

「数据与模型」页：**一个项目管多个数据集、多个模型，各自目录物理隔离**。

```
projects/<项目id>/
├─ project.json        # 名称、描述、时间、归档标记
├─ datasets/<名称>/    # 数据集版本（images/ labels/ data.yaml …）
└─ models/<名称>/      # 模型版本（权重 + asset.json）
```

怎么用：

1. **新建项目**：启动器「+ 新建项目」，填名称与描述（中文名会给一个稳定的短 id，如 `p-cf46f2`）；
2. **导入数据集 / 模型**：点「导入数据集」或「导入模型」，填本机绝对路径 → **复制**进项目目录（源目录不动）；
   数据集会自动统计图片数、类别数、文件数与体积；
3. **切换项目**：点顶栏项目 chip 或左上角品牌回启动器；切完之后的运行都归属这个项目；
4. **删除**：资产可单独删；删项目需要**输入完整项目名确认**，会删掉项目目录（数据集+模型），运行记录保留。

#### 改数据集：增删图片与历史版本

数据集跑起来之后还会变：补一批新图、剔掉拍坏的、或者发现标错了想退回去。数据集卡片上的
**「编辑与版本」**就是干这个的（管理员）：

- **增加图片**：填图片目录（可同时填标签目录），点「添加到数据集」。同名图片会跳过，不会覆盖；
- **删除图片**：勾选后删除。图片不是物理删除，而是移进数据集里的 `.trash/<时间戳>/`，需要时能捞回来；
- **历史版本**：每次增删之前都会自动快照一个版本。图片用**硬链接**保存，几乎不占额外磁盘；
  标签、类别表是真实复制，所以后续改动不会污染旧版本；
- **回滚**：点某个历史版本的「回滚到此版本」，会以它为内容**新建**一个版本，当前版本原样保留，
  不会出现「回滚把现状冲掉」的情况；
- 也可以随时点「手动快照」打一个基线。

版本目录按 `数据集名-v2`、`-v3` 递增，界面上标成 v1 / v2 / v3；它们同时作为独立数据集出现在列表里，
可以直接拿去跑工作流。

**快照是递归的**：跑过「划分数据集」的数据集有 `images/train`、`images/val` 子目录，
快照会把子目录里的图片和标签一并纳入，不会做出一个空版本。统计、图片列表、标注读写
也都按相对路径工作，`train/x.jpg` 与 `val/x.jpg` 同名也不会串。

> 划分用的是 copy 模式时，`images/` 根下会保留一份原图、`images/train|val` 里另有一份。
> 图片走**硬链接**，两份共用同一份数据、不额外占磁盘；但页面上统计的是真实文件数（会翻倍）。
> 导出训练包时只收 `train/val` 里的图，不会重复打包；确认不需要原图后删掉即可。

| 操作 | 接口 |
|---|---|
| 追加图片 | `POST /api/projects/{id}/datasets/{ds}/append` |
| 删除图片 | `DELETE /api/projects/{id}/datasets/{ds}/images` |
| 看版本 | `GET /api/projects/{id}/datasets/{ds}/versions` |
| 手动快照 | `POST /api/projects/{id}/datasets/{ds}/snapshot` |
| 回滚成新版本 | `POST /api/projects/{id}/datasets/{ds}/versions` |

#### 划分数据集与导出训练包

数据集要拿去训练，需要两件事：**划分 train/val** 和**一份能直接喂给 Ultralytics 的目录**。
这两件事都在数据集卡片上，不用离开界面。

**划分**：技能 `dataset.split`（技能目录 → 数据集 → 划分数据集）。参数：

| 参数 | 说明 |
|---|---|
| `val_ratio` / `test_ratio` | 验证集 / 测试集比例，默认 0.2 / 0 |
| `strategy` | `random` 整体随机；`stratified` 按主类别分层，并尽量保证每类在 val 里出现 |
| `seed` | 随机种子，同输入同参数必得同划分 |
| `copy_mode` | `copy` 保留原图（默认）；`move` 把原图移进 split 子目录 |
| `make_bundle` | 是否顺带打一个训练 zip。默认关闭——数据集大时很占空间，用卡片上的「训练包」按需导出更合适 |

划分完成后，数据集目录变成标准 YOLO 结构，并自动写好 `data.yaml`：

```
<数据集>/
  data.yaml          path: . / train: images/train / val: images/val / nc / names
  images/train|val   train 与 val 的图片
  labels/train|val   同名 .txt 标签
  split.json         每张图去了哪个 split、各 split 统计、seed
```

**导出训练包**：数据集卡片点「训练包」，先看到结构体检（多少图、多少标签、是否已划分、
有没有缺标签），再点「下载 zip」。包里固定带：

- `data.yaml`：路径全是相对路径，解压到任何机器都不用改
- `classes.txt`：类别表
- `images/`、`labels/`：按 split 分好的数据
- `README.md`：含可直接复制的训练命令

解压后直接：

```bash
yolo detect train data=data.yaml model=yolo11n.pt epochs=100 imgsz=640
```

打包时**图片走 store、只有文本才压缩**——JPEG 再 deflate 没有收益，194 张图的包从
「压缩几分钟」变成 3 秒出包。

**训练时直接引用**：训练技能（`train.yolo`）的 `dataset` 输入可以直接填项目数据集目录。
如果该数据集还没有 `data.yaml`，训练前会自动按 `classes.txt` + 实际目录补一份，
并在警告里提示「未划分，指标会失真，建议先跑划分」。也就是说：

| 你手上是 | 训练时会发生什么 |
|---|---|
| 已划分的数据集 | 直接用 `images/train`、`images/val` |
| 未划分的数据集 | 自动补 `data.yaml`（train=val=images），并警告指标不可信 |
| 没有类别表 | 直接报错，提示先补 `classes.txt` |

| 操作 | 接口 |
|---|---|
| 导出前体检 | `GET /api/projects/{id}/datasets/{ds}/export/info` |
| 下载训练包 | `GET /api/projects/{id}/datasets/{ds}/export?include_unlabeled=true` |

隔离边界：

| 资源 | 隔离方式 |
|---|---|
| 数据集 / 模型 | 物理隔离在 `projects/<id>/` 下，不同项目互不可见 |
| 运行记录 | 仍存 `runs/<run_id>/`，但 `run.json` 带 `project` 字段；概览、项目工作台与助手的运行查询按当前项目筛选。启动器保留跨项目的最近运行入口 |
| 工作流 | 平台级共享（流程是资产，不是数据）；运行时通过项目归属 |
| 模型 Provider | 平台级共享（同一个 DeepSeek 网关给所有项目用） |

> 控制台里的工作流、Skill 单步执行和助手发起的运行，都会自动带上**当前项目**。
> 命令行 `va run` 不归属项目（等价于平台级运行）；需要归属时用 `POST /api/runs` 带 `project` 字段。

接口：`GET/POST /api/projects`、`GET/PATCH/DELETE /api/projects/{id}`、
`GET/POST /api/projects/{id}/assets`、`DELETE /api/projects/{id}/assets/{dataset|model}/{name}`、
`GET /api/projects/{id}/runs`。

![数据与模型](shots/data-light.png)

### 4.4 上传数据集与标注（YOLO 目标检测）

「数据与模型」页 → 数据集卡片上的 **上传数据集** / **标注** 按钮。

**合并数据集**（把同项目下多个数据集合成一个）：

**删除数据集**（默认进回收站，不会直接抹掉）：

点数据集卡片上的「删除」→ 数据从列表消失，但**文件被移到项目的 `.trash/` 里**，
页面底部「回收站」会出现这条记录，可以：

| 操作 | 结果 |
|---|---|
| **恢复** | 数据集回到列表，图片与标签原样回来（同名冲突会自动加 `-restored-时间`） |
| **彻底删除** | 二次确认后从磁盘永久抹除，**不可恢复** |

- 软删除是**同盘 rename**，瞬间完成、不占额外空间；
- 只有点「彻底删除」（或调用 `?purge=true`）才会真正删文件；
- 删除整个项目仍然需要输入项目名确认，且会删项目目录（含 `.trash/`）。


「数据与模型」→ **合并数据集** → 勾选至少 2 个源 → 填新名字 → 可先「预演」再「开始合并」。

| 规则 | 说明 |
|---|---|
| 类别 | 取**并集**（按名字去重，保持首次出现顺序），各源标签第一列**自动重映射** |
| 同名图片 | 默认加 `源数据集-` 前缀；也可选「跳过重复」 |
| 空间 | 同盘优先**硬链接**（不占额外空间），跨盘才复制 |
| 安全 | 源数据集只读不动；结果是新数据集，可随时删除 |
| 可追溯 | 目标目录写 `merge_manifest.json`（来源、类别映射、文件数） |

实测：`hbb-d1` + `hbb-d2` → 4493 图 / 5355 框 / 硬链接 4493 个 / 0 拷贝 / 用时约 37 秒。

**上传**（两种方式都行）：

- 点「上传数据集」：填数据集名、类别（逗号分隔），选图片（jpg/png/bmp/webp）或 zip；
  上传后自动建立 `images/`、`labels/`、`classes.txt`；zip 里只取图片并去掉目录层级；
- 点「从服务器导入」：填本机绝对路径，复制已有 `images/ labels/ classes.txt` 目录。

限制：单文件 ≤40MB、单次 ≤600MB、单个数据集 ≤20000 张。

**标注**（浏览器里直接画，交互对齐 LabelImg）：

从数据集卡片点击「打开标注」。工具栏上能看到切图、换类、保存和最大化快捷键。切图、切换筛选或离开页面时，工作台先保存现有修改。回到数据集卡片点击「运行标注体检」，可预填该数据集的图片和标注目录，然后提交 `audit-labels`。

| 操作 | 快捷键 | 效果 |
|---|---|---|
| 在图片上拖拽 | — | 画一个新框（用当前选中类别） |
| 单击框 | — | 选中（虚线高亮 + 8 个白色手柄） |
| 拖框内部 | — | 移动位置 |
| 拖四角手柄 | — | 同时改宽高（对角固定） |
| 拖四边中点手柄 | — | 只改宽（左右）或只改高（上下） |
| 双击框 | — | 弹出类别选择器，换这个框的类 |
| 选类别 | `1`–`9` | 设当前类别；有选中框时同时改它 |
| 删除选中框 | `Delete` | |
| 撤销 / 重做 | `Ctrl+Z` / `Ctrl+Shift+Z`（或 `Ctrl+Y`） | 最多 60 步 |
| 复制 / 粘贴框 | `Ctrl+C` / `Ctrl+V` | 粘贴会偏移 10px，避免完全重叠 |
| 原地复制一份 | `Ctrl+D` | |
| 微调位置 | 方向键 / `Shift`+方向键 | 1px / 10px |
| 上一张 / 下一张 | `A` / `D`（或 `←` / `→`，无选中时） | 自动保存 |
| 缩放画布 | `Ctrl`+滚轮，`Ctrl+0` 复位 | 50%–400% |
| **最大化 / 退出** | `F`（`Esc` 也退出） | 隐藏侧栏与顶栏，画布吃满窗口 |
| 立即保存 | `Ctrl+S` | |
| 全部框选中最后一个 | `Ctrl+A` | |
| 快捷键帮助 | `H` 或 `?` | |

- 顶部工具栏：撤销/重做/复制/粘贴/副本/删除/清空/缩放/适应/快捷键/最大化，按钮会按状态置灰；
- **框不会越出图片**：拖拽画框、移动、缩放、粘贴、微调都会自动夹到图内；
  后端保存时也会做一次兜底裁剪（接口返回 `clamped` 表示修正了几个框），
  所以落盘的 `labels/*.txt` 一定是合法 YOLO（坐标在 `[0,1]` 且不溢出）；
- **最大化**：点工具栏「⤢ 最大化」或按 `F`，隐藏左侧导航与顶栏，画布从约 520px 高变为全屏高度；
  `Esc` / 再次按 `F` 退出；切到别的页面会自动恢复；
- 选中的框最后绘制（置顶），不会被其它框盖住；
- 每张图自动保存为 YOLO 格式 `labels/<同名>.txt`（`class cx cy w h`，归一化）；
- 左侧缩略图：绿点表示已标注；顶部进度条显示「已标注 / 总数」；
- 右侧「类别」面板可增删类别（改动立即写 `classes.txt`）；
- 右侧「本图标注」列出当前图的框（含 `宽%×高%`），可点选或删除。

> 产出直接就是训练可用的 YOLO 目录，`train-from-labels` 可以直接吃：
> `va run train-from-labels -i images=...\images -i labels=...\labels`

![合并数据集](shots/dataset-merge.png)

![回收站（软删除可恢复）](shots/trash-restore.png)

![标注界面](shots/workbench-v19/annotate-light-1600x1000.png)

![最大化标注（F）](shots/annotate-max.png)

#### 4.5.1 看运行结果（结果页）

运行结束后，右侧默认停在「结果」页——训练和评估到底好不好，先看这里，不用在步骤列表里翻。

**关键指标**：mAP50、mAP50-95、精确率、召回率、F1、训练轮次、图片数、真值框 / 预测框。
同名指标取第一个出现的值（一般是训练步），不会被后面的步骤覆盖成看不懂的数。

**可视化**：四张图并排，点开看大图，也能单独下载。

| 图 | 什么时候有 | 看什么 |
|---|---|---|
| 训练曲线 | 每次训练都有 | mAP 随 epoch 的走势，判断是否过拟合或还没收敛 |
| 混淆矩阵 | 有评估步骤（传了 gt） | 哪个类别被错认成哪个类别；最后一行/列是背景，分别对应误检和漏检 |
| PR 曲线 | 有评估步骤 | 每个类别的召回-精确率权衡 |
| 逐类 mAP50 | 有评估步骤 | 一眼看出哪个类别拖后腿（低于 0.7 的条目会标红） |

跑真实训练（`backend=ultralytics`）时，Ultralytics 自己生成的
`results.png`、`confusion_matrix.png`、`val_batch*_pred.jpg` 也会一并登记进来，
名称分别是「训练曲线」「混淆矩阵」「验证集预测样例」。

> 图是平台自己用 PIL 画的，不依赖 matplotlib——打包版和同事机器上都能出图。
> 出图失败只会给一条警告，不会让训练/评估本身失败。

**左侧运行列表**会直接显示 mAP50，多次训练可以横向比较，不用逐个点开。

![运行结果页](shots/v26-run-results.png)

### 4.5 助手
在工作台顶栏点「助手」或按 `Ctrl+K` 展开抽屉。可以用自然语言提交工作流、查看当前项目的运行，或生成工作流草案。

| 你说 | 会发生什么 |
|---|---|
| 「跑 quick-prelabel，图片在 D:\data\demo\images，没有权重先用 mock」 | 直接启动运行，抽屉里给出 run_id 和「打开运行监控」按钮 |
| 「上次运行怎么样」 | 查真实状态（规则路由，不经过模型，不会编造） |
| 「刚才那次为什么失败」 | 读事件流给根因和 3 条修复建议 |
| 「有哪些工作流 / 技能 / 运行记录」 | 列清单 |
| 「用 VLM 给图片打伪标签，然后出体检报告」 | 生成工作流草案（可保存为工作流并打开） |

生成的草案点「保存为工作流」会先做编译校验再写入 `config/workflows/`，随后自动出现在「工作流」页；
如果跑的是 `agent-plan` 工作流（而不是助手），它默认也会自动安装。

- 快捷键：`Ctrl+K` 聚焦输入框，`Enter` 发送、`Shift+Enter` 换行，`Esc` 收起抽屉；
- 抽屉里每条回复带动作卡片：运行卡片（run_id + 跳转）、草案卡片（展开 YAML / 保存 / 复制）、状态卡片、诊断卡片；
- 没有可用模型时会降级为**关键词规则**（跑工作流、查状态、列清单仍然可用）；
- 对话按账号与项目保存在浏览器会话中，切项目时切换上下文。回复标明「规则处理」「模型处理」或「已降级」。

> 助手只做三件事：把话变成动作、把动作交给工作流执行、把结果翻译成人话。
> 所有真实计算仍在工作流里，可在「运行监控」复核。

### 4.6 设置（子页面）

在侧栏「管理」或顶栏齿轮打开设置。这里有五个分区。

| 分区 | 内容 |
|---|---|
| **外观** | 主题三选一（明亮 / 暗黑 / 跟随系统）+ **字体大小四档**（92% / 100% / 108% / 116%）+ 界面动效开关 + 快捷键速查 |
| **模型与 API** | Provider 卡片：类型、模型、接口地址、密钥状态（掩码）、测试连接、拉取模型列表、设为默认、编辑/删除（见第 8 节；仅管理员可改） |
| **项目** | 当前项目信息、切换/新建、重命名、删除、数据集与模型入口、隔离规则说明 |
| **用户** | 账号列表、新建、改角色（管理员/操作员）、重置密码、禁用/删除（仅管理员可见） |
| **关于** | 版本、Skill/工作流数量、运行目录、配置位置、文档链接、设计约定 |

- 顶栏**齿轮**与左侧「设置」等价，都进这个页面；
- 顶栏**月亮/太阳图标**可一键切明暗，不必进设置；
- 偏好保存在本浏览器（`localStorage`），刷新不丢；URL 参数可临时指定：`?theme=light`、`?theme=dark`、`?theme=auto`、`?motion=off`。

![设置 · 模型与 API](shots/settings-models-light.png)

![设置 · 用户](shots/settings-users-light.png)

### 4.7 交付包（一键出客户验收文档）

交付/验收时客户要看的不是"你跑通了"，而是：**用了哪批数据、类别怎么定义、指标多少、参数是什么、出问题怎么复现**。
这些信息平台每次运行都记着（`run.json` + 事件流 + 产物哈希），交付包把它们汇总成**单文件 HTML**。

**在控制台**，选择一次已结束的运行，点击「生成交付包」，可填写客户、项目和结论，生成完成后下载。运行监控左栏的「交付包」列出当前项目各次运行的已有文件。同一次运行显示最新生成的版本，可以直接下载。

**在命令行**：

```powershell
va deliver 20261125-101745-quick-prelabel-d089 `
    --title "风机叶片预标注 · 交付包" `
    --client "XX 制造" --project "叶片巡检" `
    --note "预标注 16 框，低置信 4 框待复核" `
    --save D:\交付\叶片巡检-v1.html
```

交付包里包含：

| 板块 | 内容 | 用途 |
|---|---|---|
| 封面 | 客户、项目、run_id、状态、起止时间、耗时 | 文档标识 |
| 关键结果 | mAP50 / mAP50-95 / P / R / 图片数 / 框数 / 类别数 / 产物数 | 一眼看结果 |
| 类别定义 | 类别表 + 每类框数 | 和客户对齐口径 |
| 训练配方 | backbone、epochs、imgsz、batch、device、seed | 证明可复现 |
| 执行步骤 | 每步 skill、状态、耗时、说明 | 过程留痕 |
| 标注样例 | 叠框预览图（内嵌 base64） | 直观效果 |
| 产物清单 | 每个产物的路径 / 类型 / 大小 / **sha256** | 审厂追溯 |
| 复现方式 | `va run ...` 完整命令（含全部参数） | 换人也能跑 |
| 需要关注 | 错误与告警（密钥自动脱敏） | 风险提示 |

- 文件默认落在 `runs/<run_id>/deliverable/delivery.html`，**自包含、离线可打开、可直接打印存档**；
- 也可通过接口拿：`POST /api/runs/{id}/deliverable` → `{url}`，再 `GET` 下载；
- 图片内嵌有预算控制（默认最多 12 张、单张压缩到 900px），体积一般在 100–300KB。

![交付包](shots/delivery-package.png)

### 4.8 界面上的「使用说明」

三个入口，随时可查：

- 左侧导航底部 **使用说明**（新标签页打开，建议直接收藏）；
- 顶栏右侧 **?** 图标；
- 设置 → 外观 → **打开说明书**。

也可以直接记短链：<http://127.0.0.1:8770/manual>（等价于 `/static/manual.html`）。
手册页自带目录、代码复制、打印/存 PDF、明暗切换，且与控制台共用主题偏好。

---

## 5. 命令行参考

所有命令都支持 `--home <目录>` 指定平台根目录（默认当前目录或环境变量 `VISIONAGENT_HOME`）。

### 5.1 查看能力

```powershell
va skills list                    # 全部 Skill（类别、id、名称、依赖是否就绪）
va skills list --category viz     # 只看可视化类
va skills show autolabel.yolo     # 端口 + 参数 + JSON Schema
va skills validate                # 注册表自检（id 冲突、端口非法等）
```

### 5.2 工作流

```powershell
va workflows list                 # 内置工作流一览
va workflows show quick-prelabel  # 输入、步骤、条件
va workflows validate             # 全部校验（含类型兼容 warning）
```

### 5.3 运行

```powershell
va run <名称或YAML路径> [-i 输入=值 ...] [-p 参数=值 ...] [--run-id ID] [--resume] [--json] [-q]
```

- `-i` / `--input`：工作流输入，值会先按 JSON 解析，失败再按字符串（`[\"cat\",\"dog\"]`、`true`、`0.35` 都可以）；
- `-p` / `--param`：运行参数，覆盖 YAML 里的默认值；
- `--run-id`：指定运行 ID（配合 `--resume` 续跑）；
- `--json`：额外输出结构化结果，便于脚本消费；
- `-q`：不打印实时事件。

### 5.4 运行记录

```powershell
va runs list --limit 20
va runs show <run_id>             # 完整 run.json
```

### 5.5 模型配置

```powershell
va providers list                      # 看所有 provider、密钥状态与默认项
va providers test example              # 真发一次最小请求验证连通性
va providers models example            # 拉取该网关的模型列表
va providers set-default deepseek      # 切换默认 provider
va providers set-key deepseek          # 交互式写入密钥（不回显、不进命令历史）
```

### 5.6 HTTP 接口（给脚本/别的系统用）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/agent/chat` | 常驻助手的后端：`{message, history}` → `{reply, actions}` |
| POST | `/api/runs` | 启动工作流：`{workflow, inputs, params}` → `{run_id}` |
| GET | `/api/runs/{id}` / `/api/runs/{id}/events` | 运行状态 / 增量事件 |
| POST | `/api/workflows` | 保存工作流 YAML（会先编译校验） |
| POST | `/api/skills/{id}/run` | 单步执行一个 Skill（记录 skill 字段，可再执行） |

### 5.7 其他

```powershell
va doctor                         # 环境/依赖/Provider/Skill 自检
va serve --port 8770              # 启动控制台（127.0.0.1）
va plan "用已有 YOLO 模型给图片打预标注并出报告" --save my.yaml
va plan "..." --save my.yaml --run -i images=D:\data\demo\images   # 生成并立即运行
```

`va plan` 是 Agent 入口：有可用大模型时让它生成工作流 YAML 并用编译器校验（失败自动回炉重试，最多 3 轮）；没有大模型时按关键词模板降级生成，**不会假装成功**。

---

## 6. 七个内置工作流

| 名称 | 什么时候用 | 必需输入 | 产出 |
|---|---|---|---|
| `quick-prelabel` | 有历史 YOLO 权重，先批量出伪标签 | `images` | 标签集、预览图、低置信度清单、总览图、HTML 报告 |
| `vlm-bootstrap` | 没有可用模型，靠多模态大模型冷启动 | `images`（+`classes`） | 伪标签、原始响应、失败清单、报告 |
| `audit-labels` | 已有标注，做质量体检与交付 | `images`、`labels` | 分布图、叠框图、总览图、人工vs自动对比、报告、环境快照、审计事件 |
| `dataset-audit` | 新到一批素材，先固化版本再体检 | `images`、`labels` | 数据集版本（含 data.yaml）、train/val 划分、校验问题、统计 |
| `train-from-labels` | 从标注训练到可部署模型 | `dataset` | 权重、训练指标、导出模型、（可选）评估指标 |
| `agent-plan` | 不知道该用哪个流程，用自然语言描述 | `text` | 可校验的工作流 YAML，**并自动安装到工作流目录**（+ 可选标注体检） |
| `hello` | 验证安装/引擎是否正常 | 无 | 文本产物 |

### 6.1 输入怎么填

**图片目录**：`D:\data\demo\images`，支持子目录递归。
**标签目录**：YOLO 是 `*.txt` 目录（可带 `classes.txt`/`data.yaml`）；也支持 COCO `.json`、LabelMe 目录、CSV，格式自动识别。
**数据集目录**：含 `data.yaml`，`images/` 与 `labels/` 平行（`dataset-audit` 的产出直接可用）。
**模型路径**：本地 `.pt` / `.onnx` 的绝对路径，或放在 `.cache\visionagent\models\` 下的文件名。

### 6.2 常用参数

| 参数 | 作用 | 典型值 |
|---|---|---|
| `backend` | 推理/训练后端 | `auto`（默认，有真权重就用）/ `mock`（无权重演示）/ `ultralytics` |
| `conf` / `iou` | 置信度与 NMS 阈值 | `0.25` / `0.45` |
| `imgsz` | 推理/训练输入尺寸 | `640` |
| `device` | 计算设备 | `auto` / `cpu` / `0` |
| `epochs` | 训练轮数 | `50`（演示用 `2`） |
| `skip_viz` | 只要标签不出图 | `true` / `false` |
| `provider_name` | 用哪个大模型 provider | 默认取平台配置，如 `openai_compat` / `ollama` |

---

## 7. 常见任务菜谱

### 7.1 给一批新图打预标签（有 YOLO 权重）

```powershell
va run quick-prelabel -i images=D:\data\new_batch\images `
  -i model=D:\weights\best.pt `
  -p conf=0.3 -p skip_viz=false
```

跑完把 `runs\<id>\steps\detect\out\labels\` 交给标注同学复核；`low_confidence` 是建议优先看的那批框。

### 7.2 没有模型，用大模型先粗标

```powershell
# 先配好 provider（见第 8 节），然后：
va run vlm-bootstrap -i images=D:\data\new_batch\images `
  -i 'classes=["person","helmet","vest"]'
```

产物里 `summary` 有调用次数与 token 估算，`failures` 列出失败图片及原因，`labels_json` 保留模型原始回答便于追溯。

### 7.3 检查人工标注质量

```powershell
va run audit-labels -i images=D:\data\demo\images -i labels=D:\data\demo\labels
```

报告里会列出：空图比例、类别失衡、极小框、重复框、越界框、类别表里完全没出现的类。

### 7.4 人工 vs 自动对比

```powershell
va run audit-labels -i images=... -i labels=D:\data\gt_labels -i auto_labels=D:\runs\...\labels
```

`viz.compare` 会输出双色对比图和 precision/recall 近似值，快速判断模型漏标/误标在哪。

### 7.5 从标注到模型

```powershell
# 1) 固化数据集 + 划分
va run dataset-audit -i images=D:\data\demo\images -i labels=D:\data\demo\labels

# 2) 用上一步 datasets\dataset 目录训练、导出
va run train-from-labels -i dataset=runs\<id>\steps\ingest\out\datasets\dataset `
  -p epochs=50 -p backend=ultralytics
```

CPU 环境很慢，建议先 `-p epochs=2 -p backend=mock` 验证参数与产物结构，再上有 GPU 的机器。

### 7.6 描述需求，让 Agent 起草并自动装进平台

两种入口，都会把结果**装进 `config/workflows/`**，跑完就能在「工作流」页看到并直接运行：

```powershell
# 入口 1：控制台「工作流」页跑 agent-plan（推荐）
#   text=用 VLM 给图片打伪标签，然后出体检报告
#   install=true（默认）→ 生成后自动安装

# 入口 2：命令行
va plan "把标注数据训练并导出 onnx" --save train.yaml     # 只落盘到指定位置，不安装
va run agent-plan -i "text=用 VLM 给图片打伪标签并出体检报告"   # 生成 + 安装 + 可立即运行
va run vlm-pseudo-label-and-report -i images=D:\data\demo\images -i "classes=[circle,rect,triangle]"
```

- 安装时会先做**编译校验**：skill 不存在、端口写错、有环 → 直接拒绝，不会污染工作流目录；
- 重名默认自动改名（`-2`、`-3`），参数 `install_conflict` 可选 `rename|overwrite|error`；
- 文件名即工作流名，YAML 内 `name` 会同步，避免列表里出现两个同名流程；
- 安装产物在「运行监控」的 `install` 步骤里能看到路径与步数；也能在运行详情的 YAML 产物上点「安装为工作流」手动补装。

> 生成的质量取决于描述的具体程度：说清"处理什么目录、用哪条路线（YOLO 权重 / VLM / 训练）、要什么产出"，
> 生成的工作流通常一次就能跑。装完先点「运行工作流」跑一遍最稳。

---

## 8. 模型配置（大模型 / 视觉模型）

平台里所有需要大模型的地方——VLM 批量标注、Agent 规划、标注审阅、失败解释——都用同一份模型配置。
**不用改代码、不用重启**：在控制台「设置 → 模型与 API」配置，保存后立即生效。

### 8.1 在控制台里配（推荐）

左侧导航 **设置 → 模型与 API** → 卡片列表 → 「+ 新增 Provider」或「编辑」：

| 字段 | 说明 | 例子 |
|---|---|---|
| 标识 name | 唯一名字，小写字母/数字/`_`/`-` | `example`、`deepseek`、`local` |
| 类型 kind | `openai`（任意兼容网关）/ `ollama` / `anthropic` / `mock` | `openai` |
| 接口地址 base_url | 到 `/v1` 为止 | `https://api.deepseek.com/v1` |
| 模型 model | 文本模型 | `deepseek-chat` |
| 视觉模型 vision_model | 能看图的模型；留空则复用 model | `example-c1` |
| API Key | 粘贴后保存；**不回显**，列表只显示 `sk-ab***yz` | — |
| 密钥环境变量 api_key_env | 不填 key 时从这个环境变量读 | `DEEPSEEK_API_KEY` |
| temperature / max_tokens / 超时 / 重试 | 调用参数 | `0.2 / 4096 / 120 / 2` |

卡片上的操作：

- **测试连接**：真发一次最小请求，返回耗时与模型名（失败会给出 auth / rate_limit / network 等归类）；
- **模型列表**：按 `base_url` 拉 `/models`（Ollama 走 `/api/tags`），点条目复制模型 id；
- **设为默认**：之后所有 skill 默认用它；
- **编辑 / 删除**：删除会同时清掉本机保存的密钥；当前默认 provider 不能直接删。

> 本机已预置五个 provider：`local-vlm`（本地部署 Qwen3-VL-32B，网关 `vlm-gateway.example.com`，**VLM 标注推荐**）、
> `example`（DeepSeek 网关，默认，支持图片）、`deepseek`（官方接口，待填 key）、`local`（Ollama）、`mock`（离线兜底）。

### 8.1.1 用 Qwen3-VL 做自动标注（本机已配好）

`local-vlm` 已经接入并且实测通过（204ms 响应、13 个可用模型）：

| 字段 | 值 |
|---|---|
| kind | `openai` |
| base_url | `https://vlm-gateway.example.com/v1 |
| model / vision_model | `local-qwen3-vl-32b` |
| api_key_env | `LOCAL_VLM_API_KEY` |

三种用法：

```powershell
# 1) 跑 VLM 冷启动工作流（推荐，一次产出标签 + 校验 + 总览 + 报告）
va run vlm-bootstrap -i images=D:\data\blade\images `
    -i "classes=[blade,crack,erosion]" `
    -p provider_name=local-vlm -p max_images=2

# 2) 不知道类别时让模型自己命名
va run vlm-bootstrap -i images=D:\data\blade\images `
    -p provider_name=local-vlm -p allow_new_classes=true

# 3) 单步执行（控制台「技能目录」→ 选中技能 → 单步执行，或 HTTP）
#    params: {"provider_name": "local-vlm", "allow_new_classes": true}
```

控制台里跑同一个工作流：**工作流 → vlm-bootstrap → 运行参数 `provider_name` 填 `local-vlm`**。

> 想让整个平台默认用它（Agent 规划、审阅也走它）：模型页卡片点「设为默认」，
> 或 `va providers default local-vlm`。默认换成纯视觉模型后，Agent 规划质量可能变化，建议保留 `example` 做规划、`local-vlm` 专做标注。

**输出格式（重要）**：VLM 标注产出的 `labels/*.txt` 是**标准 5 列**（`class cx cy w h`），
可以直接喂给 `train-from-labels`。置信度不进标签文件，保留在 `raw_results.json` 与 summary 里
（ultralytics 只接受 5 列，多一列会把整批图判成 corrupt）。

### 8.2 密钥存在哪

| 内容 | 位置 | 是否入库 |
|---|---|---|
| 连接信息（base_url / model / …） | `config/providers.yaml` | 是（不含密钥） |
| API Key | `config/local.yaml` 的 `provider_keys` | **否**（.gitignore） |
| 也可用环境变量 | `api_key_env` 指定的变量 | 否 |

解析顺序：**控制台保存的密钥 → 环境变量**。所以 CI/服务器上可以完全不写文件，只设环境变量。

命令行也可以直接用环境变量临时覆盖某个 provider：

```powershell
$env:VISIONAGENT_KEY_EXAMPLE = "sk-..."   # 对应 provider 名大写
```

### 8.3 HTTP 接口（给脚本/别的系统用）

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/providers` | 列表（含 `has_key` / `key_source` / `masked_key`，无明文） |
| GET | `/api/providers/{name}` | 单个详情 |
| POST | `/api/providers` | 新增或更新（body 同表单；`api_key` 只在写入时用） |
| DELETE | `/api/providers/{name}` | 删除（默认 provider 返回 409） |
| POST | `/api/providers/{name}/default` | 设为默认 |
| POST | `/api/providers/{name}/test` | 真发一次最小请求验证 |
| GET | `/api/providers/{name}/models` | 拉取可用模型列表 |

示例：

```powershell
curl.exe -X POST http://127.0.0.1:8770/api/providers -H "Content-Type: application/json" -d '{
  "name": "deepseek", "kind": "openai",
  "base_url": "https://api.deepseek.com/v1",
  "model": "deepseek-chat", "api_key_env": "DEEPSEEK_API_KEY",
  "api_key": "sk-xxx", "set_default": true
}'
curl.exe -X POST http://127.0.0.1:8770/api/providers/deepseek/test
```

### 8.4 YOLO 权重（离线）

1. 把 `.pt` 放到 `.cache\visionagent\models\`，或直接用绝对路径传给 `-i model=`；
2. `backend` 用 `auto`（默认）：本地有文件就真推理，没有就报错并提示，**不会偷偷联网下载**；
3. ONNX 推理需要 `onnxruntime`（已装）；导出 ONNX 需要 `onnx`（`pip install onnx`）。

### 8.5 用哪个模型

- 纯文本任务（规划、解释、写提示词）用便宜的 `deepseek-chat` 即可；
- 视觉任务（VLM 打标）必须选**支持图片输入**的模型或网关，否则会报 400；
- 换模型不用改代码：`-p provider_name=ollama -p model=qwen2.5vl:7b`；
- 没有可用模型时用 `mock`：流程能跑通但**结果没有意义**，`summary.mock=true` 会标明。

---

## 9. 数据在哪、怎么备份与清理

```
visionagent\
├─ runs\        # 每次运行的输入快照、事件、产物（占空间最多）
├─ data\        # 你自己的素材
├─ .cache\      # 模型缓存、临时文件（可删，会重新生成）
├─ config\      # 平台配置、Provider、工作流
└─ src\         # 代码
```

| 需求 | 做法 |
|---|---|
| 备份某次结果 | 整个 `runs\<run_id>\` 拷走即可（产物相对路径 + sha256 齐全） |
| 清理磁盘 | 删 `runs\` 下旧目录；`runs\.tmp\` 可随时清空 |
| 迁移平台 | 拷代码 + `config\` + 需要的 `runs\`；`data\` 自行安排 |
| 看某次用了什么参数 | `runs\<run_id>\run.json` 里有完整输入、参数、环境快照 |

---

## 10. 故障排查（FAQ）

| 现象 | 原因 | 解决 |
|---|---|---|
| `未找到本地权重` | 离线环境不允许自动下载 | 把 `.pt` 放进 `.cache\visionagent\models\`，或传绝对路径；演示用 `-p backend=mock` |
| `缺少依赖 ultralytics` | 装到了别的 Python | 用 `.venv\Scripts\python.exe -m ...` 执行，别用系统 `python` |
| `provider 无可用密钥` | 密钥没配 | 控制台「设置 → 模型与 API」填 API Key，或设 `api_key_env` 对应的环境变量 |
| 测试连接返回 `auth` | key 无效/过期/与网关不匹配 | 到网关后台确认 key；注意 key 与 base_url 必须同一家 |
| 测试连接返回 `404` | base_url 少了 `/v1` 或多写路径 | OpenAI 兼容网关一般以 `/v1` 结尾 |
| VLM 报 `400 image` | 选的模型不支持图片 | 换支持视觉的模型（如本机 `example-c1` / `qwen2.5vl`） |
| `图片目录不存在` / 判定失败 | 路径写错或没权限 | 点输入框旁的「浏览」选目录，确认盘符存在 |
| 控制台打不开 | 端口被占用 | `va serve --port 8771`；或先关掉旧进程 |
| 页面样式错乱 | 浏览器缓存了旧 CSS | `Ctrl+F5` 强刷 |
| 训练特别慢 | CPU 推理/训练 | 用 GPU 机器；或先 `backend=mock` 验证流程 |
| 运行卡住 | 大模型超时/网络慢 | 看「运行监控」事件流定位到具体步骤；调大 `timeout_s` 或减小批量/并发 |
| 断点续跑没生效 | 输入指纹变了 | 检查是否改了 `-i`/`-p`；只有完全一致才会标记 `cached` |
| 产物显示「文件缺失」 | 目录被手动删了 | 重新运行；或确认 `runs\<id>` 还在 |

**看日志的三个入口**：控制台事件流 → `runs\<id>\events.jsonl`（结构化）→ `runs\<id>\run.log`（人类可读）。

---

## 11. 扩展开发

### 11.1 加一个 Skill

1. 在 `src\visionagent\skills\<命名空间>\` 新建文件；
2. 继承 `Skill`，声明 `id` / `name` / `Inputs` / `Outputs` / `Params`，实现 `run(ctx, inputs, params)`；
3. 在包 `__init__.py` 导出 `SKILLS`；
4. 重启控制台，新 Skill 自动出现在「技能目录」，也能被工作流和 Agent 使用。

```python
from pydantic import BaseModel
from visionagent.kernel.contracts import PortSpec, SkillResult
from visionagent.kernel.skill import Skill


class CropParams(BaseModel):
    size: int = 512


class CropSkill(Skill):
    id = "viz.crop"
    name = "居中裁剪"
    category = "viz"
    Inputs = {"images": PortSpec(type="image_set", required=True)}
    Outputs = {"images": PortSpec(type="image_dir")}
    Params = CropParams

    def run(self, ctx, inputs, params: CropParams) -> SkillResult:
        ...
        return SkillResult(outputs={"images": art})


SKILLS = [CropSkill]
```

细节与硬性约束见仓库 `docs/skill-spec.md`。

### 11.2 加一个工作流

在 `config\workflows\` 放一个 YAML，`va workflows validate` 通过即可在控制台看到。语法见仓库 `docs/workflow-spec.md`。

### 11.3 改界面

样式与主题规范见仓库 `docs/ui-design.md`：所有颜色/圆角/阴影都用 token，改主题只改 token 层；新增组件要覆盖明暗两套，并用 `tools\ui_probe.py` 回归（`--overflow` 查溢出、`--click` 验交互、`--shot` 出图）。

---

## 12. 术语表

| 术语 | 含义 |
|---|---|
| **端口（Port）** | Skill 的输入/输出声明，带类型（`image_set`、`label_set`、`model`、`json`…） |
| **表达式** | 工作流里的 `${...}`，可引用 `inputs` / `params` / `steps.<id>.outputs.<port>` / `env`，支持比较、算术、三元 |
| **foreach** | 对列表逐项调用同一 Skill，可设并发，结果聚合成列表或字典 |
| **input_hash** | 步骤的输入指纹，用于断点续跑与"复用上次结果" |
| **cached** | 该步骤本次没有真正执行，复用了同 run 上次的成功结果 |
| **mock 后端** | 不加载真实模型、按确定性规则造结果的模式，用于无权重环境跑通流程与做测试 |
| **mock provider** | 不联网的大模型替身，返回可解析的固定结构，用于测试与演示 |
| **Artifact** | 登记的产物：相对路径 + 类型 + 大小 + sha256 |
| **伪标签** | 模型自动生成、尚未人工确认的标注，需复核后才能进训练集 |

---

### 不走工作流：逐个技能单步执行

有些任务不值得编排成工作流（一次性试参数、临时补一步、看看某个能力的效果），
这时可以直接在**技能目录**里逐个执行技能，把上一个技能的产物喂给下一个：

1. 打开 技能目录，按类别或关键词找到技能，点开卡片；
2. 填「执行输入」（目录、标签集等），参数按 JSON Schema 自动渲染；
3. 点 **单步执行**，会生成一条运行记录（与工作流运行同样的事件流、产物与日志）；
4. 「最近执行」里可以看到这个技能的历史执行，点 **用这次参数再执行** 直接复跑，
   或点 **查看** 进入运行详情，把产物路径复制给下一个技能的输入；
5. 攒成固定步骤后，再用工作流的 YAML 把这几步连起来，就能重复跑了。

> 单步执行同样归属当前项目，运行记录可在「运行监控」里按 `单步执行` 分组找到。

## 附：常用命令速查

```powershell
va doctor                                         # 自检
va skills list                                    # 能力清单
va skills show autolabel.yolo                     # 某个能力怎么用
va workflows list                                 # 流程清单
va providers list                                 # 模型配置与密钥状态
va providers test example                         # 测连通性
va run quick-prelabel -i images=<图片目录> -p backend=mock
va run audit-labels -i images=<图片目录> -i labels=<标签目录>
va run train-from-labels -i dataset=<数据集目录> -p epochs=2 -p backend=mock
va plan "<一句话需求>" --save plan.yaml
va runs list                                      # 历史运行
va serve --port 8770                              # 打开控制台（http://127.0.0.1:8770/manual 看本手册）
```

---

## 附：文档维护

本文档源文件是 `docs/manual.md`，控制台里的手册页由脚本生成：

```powershell
python tools/build_manual.py           # 改完 manual.md 后重新生成
python tools/build_manual.py --check   # 校验手册页是否与源文件一致（CI/自检用）
```

*文档随代码更新。发现说明与实现不一致时，以 `va skills show <id>`、`va workflows show <名称>` 的输出为准，并欢迎提 issue 修正本文。*
