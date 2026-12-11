# Skill 开发契约（v0.1）

> 写一个新能力前先读本文。所有 Skill 必须满足：**可单测、可复用、可编排、可被 UI/Agent 自动发现**。

## 0. 能力不够时：扩展 Skill，别把需求退回给用户

这条是**优先级最高**的约定。

用户说的事，现有 skill 做不到（缺端口、缺参数、缺产物、缺一个步骤），正确反应是**把能力补上**，
不是让用户手动拼步骤、也不是回一句「做不到」。

按这个顺序选：

| 优先级 | 做法 | 例子 |
|---|---|---|
| 1 | **给现有 skill 加参数** | 「随机抽 40 张」→ `dataset.scan` 加 `shuffle` + `seed` |
| 2 | **组合现有 skill**（写工作流/编排） | 「标注完再训练」→ scan → autolabel → validate → ingest → split → train → eval |
| 3 | **写新 skill** | 现有能力确实没有对应动作时（如「存入项目模型」→ `model.save`） |
| 4 | 明确告诉用户缺什么、为什么 | 只有在缺外部条件（密钥、数据、算力）时才走这条 |

判定「缺能力」的三个信号：

- 端口类型对不上（要 `dataset`，只有 `label_set`）
- 参数表达不了（要抽样比例，只有 `limit` 从头截断）
- 产物缺一环（要 PR 曲线，只有 metrics 数字）

写新 skill 的完整清单：

1. `src/visionagent/skills/<category>/<name>.py`，继承 `Skill`，声明 `id / Inputs / Outputs / Params / TimeoutS`
2. 产物一律 `ctx.save_artifact(...)` 落在 run 目录内，禁止写外部路径
3. 随机性必须吃 `seed`；长循环每 N 次 `ctx.check_cancel()`
4. 重依赖惰性 import + `Needs` 声明
5. `SKILLS = [YourSkill]`（注册表自动发现）
6. **补测试**：单测（边界/空输入/失败路径）+ 一条「能不能被编排」的检查
7. 如果它会产出新类型的产物，同步 `kernel/contracts.py` 的 `CATEGORIES` 与 UI 的展示逻辑

反例（本仓库真实踩过）：把「保存 pt 到项目模型」硬编码进 chat 分支，而不是让 `model.save`
支持 `format=pt` 且不依赖导出步骤——结果用户换一句话就失效。

## 1. 最小实现

```python
# src/visionagent/skills/label/convert.py
from __future__ import annotations
from pydantic import BaseModel, Field
from visionagent.kernel.contracts import PortSpec, Skill, SkillResult
from visionagent.kernel.artifacts import as_path


class ConvertParams(BaseModel):
    from_format: str = Field("yolo", description="源格式: yolo|coco|labelme")
    to_format: str = Field("coco", description="目标格式: yolo|coco|labelme|csv")
    class_names: list[str] | None = None


class LabelConvert(Skill):
    id = "label.convert"
    name = "标签格式互转"
    category = "label"
    summary = "YOLO / COCO / LabelMe / CSV 标签互转，保持类别映射"
    Inputs = {"labels": PortSpec(type="label_set", required=True)}
    Outputs = {"labels": PortSpec(type="label_set"), "report": PortSpec(type="json")}
    Params = ConvertParams

    def run(self, ctx, inputs, params: ConvertParams) -> SkillResult:
        src = as_path(inputs["labels"])
        ctx.info(f"converting {src} {params.from_format}->{params.to_format}")
        ...
        art = ctx.save_artifact(out_dir, kind="label_set")
        return SkillResult(outputs={"labels": art, "report": {...}}, metrics={"files": n})


SKILLS = [LabelConvert]
```

## 2. 硬性规则

| 规则 | 说明 |
|---|---|
| **id** | `^[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*$`，全局唯一，如 `autolabel.yolo`、`viz.report` |
| **输入/输出** | 必须用 `PortSpec` 声明；文件/目录类端口传 `Artifact` 对象，用 `as_path()` 取路径；也兼容 `str`/`Path`（便于单测） |
| **参数** | 必须是 pydantic `BaseModel` 子类；所有默认值写进模型；禁止 `**kwargs` 无约束扩展 |
| **产物** | 必须落在**本次 run 目录**（`ctx.run_dir`）内，通过 `ctx.save_artifact(path, kind=..., meta=...)` 登记；通常写到 `ctx.out_dir()`。允许登记上游步骤的产物（同 run 内引用），但**禁止**写到 run 目录之外 |
| **幂等** | 相同输入 + 相同参数 + 相同 skill 版本 ⇒ 相同输出（随机性必须接受 `seed` 参数） |
| **取消** | 长循环（逐图推理、逐请求）每 N 次调用 `ctx.check_cancel()`，被取消抛 `CancelledError` |
| **日志** | 用 `ctx.info/warn/error/emit`；关键进度用 `ctx.emit("progress", done=i, total=n)`，禁止裸 `print` |
| **依赖** | 重依赖（ultralytics/torch/onnx）**惰性 import**，缺失时抛 `MissingDependencyError("ultralytics")`，并在 `Needs` 里声明 |
| **模型加载** | 权重缓存到 `config.cache_dir/models`，同进程内复用（模块级 LRU），不要每次重新加载；**推理类 skill 禁止触发联网自动下载**：权重不存在时直接 `InvalidInputError` 并提示放置路径 |
| **大文件** | 图片/标签逐个处理，禁止一次性全量读入内存；目录产物支持万级文件 |
| **超时** | 声明 `TimeoutS`（秒）供引擎兜底 |
| **输入解析** | 图片类输入用 `shared.images.resolve_images()`（兼容目录/清单/路径列表）；标签类输入用 `shared.labels.load_labels()` + `kernel.artifacts.as_path()`；不要自己猜类型 |
| **确定性** | `Deterministic = False` 时必须提供 seed；UI 会提示不可缓存 |

## 3. 端口类型

| type | 语义 | 典型值 |
|---|---|---|
| `image_dir` | 图片目录 | `Artifact(path="steps/scan/out/images")` |
| `image_set` | 一组图片：目录 / 清单 / 路径列表（`resolve_images` 统一切换） | `dataset.scan` 的 `images` 输出 |
| `label_set` | 标签集合（目录 + 格式元数据） | YOLO txt 目录 / COCO json / labelme 目录 |
| `dataset` | 数据集版本（images+labels+classes+split） | 目录 |
| `model` | 权重（.pt/.onnx） | 路径字符串或 Artifact |
| `file` / `dir` | 任意文件/目录 | Artifact |
| `json` | 结构化数据（可内联） | dict |
| `table` | 表格数据 | list[dict] |
| `report` | 报告产物（html/md/pdf） | Artifact |
| `text` / `number` / `bool` | 标量 | str/int/float/bool |
| `any` | 不限 | — |

兼容规则：`any` 与任意类型兼容；同类型兼容；`file`↔具体类型给予 **warning** 而非错误（v0.1 宽松，便于演进）。

## 4. 上下文 API（`SkillContext`）

```python
ctx.run_id: str
ctx.step_id: str
ctx.run_dir: Path            # runs/<run_id>
ctx.step_dir() -> Path       # runs/<run_id>/steps/<step_id>，自动创建
ctx.workdir() -> Path        # 临时目录（run 结束可清理）
ctx.save_artifact(path, kind, meta=None, name=None) -> Artifact
ctx.save_json(name, obj) -> Artifact
ctx.save_text(name, text) -> Artifact
ctx.info(msg, **fields); ctx.warn(...); ctx.error(...)
ctx.emit(type, **fields)     # 结构化事件 → events.jsonl + SSE
ctx.check_cancel()           # 被取消时抛 CancelledError
ctx.progress(done, total, message="")   # 便捷进度事件
ctx.config: PlatformConfig
ctx.get_secret(name) -> str | None      # 从环境变量取（不落盘、不进日志）
ctx.param_overrides?         # 不需要
```

## 5. 结果对象

```python
SkillResult(
    outputs={"labels": Artifact},        # key 必须与 manifest Outputs 一致
    metrics={"images": 120, "boxes": 431},  # 数值，UI 画卡片
    artifacts=[art],                     # 可选：额外登记产物
    message="已标注 120 张，平均 3.6 框/图",
    warnings=["3 张图片解码失败"],
)
```
- `outputs` 的 key 未在 manifest 声明 → 校验失败（开发期直接报错，避免契约漂移）。
- 所有 `Artifact` 会自动补进 `artifacts`。

## 6. 错误约定

只抛 `visionagent.kernel.errors` 里的类型：

| 异常 | 场景 | 引擎行为 |
|---|---|---|
| `InvalidInputError` | 输入不合法（缺文件、格式不符） | 立即失败，不重试 |
| `MissingDependencyError` | 缺少可选依赖 | 立即失败，提示安装命令 |
| `ExternalServiceError` | LLM/服务端 5xx、超时 | 可重试（尊重 retry 配置） |
| `SkillTimeoutError` | 超过 TimeoutS | 失败/可重试 |
| `CancelledError` | 用户取消 | 标记 cancelled，不再执行后续步骤 |
| 其它异常 | 未预期 | 记 traceback，步骤失败 |

## 7. 目录与导出约定

```
src/visionagent/skills/<namespace>/
├─ __init__.py      # from .xxx import SKILLS as _S; SKILLS = [*_S, ...]
└─ <name>.py        # 每个文件一组内聚 skill，文件末尾 SKILLS = [...]
```
- 包内 `__init__.py` 必须导出 `SKILLS: list[type[Skill]]`；注册表自动发现并校验。
- 不要修改 `kernel/`、`workflow/`、`shared/`（属主不同）；缺公共工具就在自己包内实现或提 issue。
- 每个 skill 至少 2 个单测：正常路径 + 错误路径（缺输入/坏文件）。

## 8. 测试要求

```python
from visionagent.kernel.runner import run_skill_direct   # 不依赖工作流引擎

def test_convert(tmp_path, demo_labels):
    res = run_skill_direct("label.convert", inputs={"labels": tmp_path/"labels"},
                           params={"to_format": "coco"}, workdir=tmp_path)
    assert res.outputs["labels"].kind == "label_set"
```
- 测试必须能在**无网络、无 GPU、无 API key** 下通过（VLM/训练类用 mock 或 skipif）。
- 生成图片用 PIL 现画，不要提交二进制 fixture（>100KB）。

## 9. 提交前自检

- [ ] `python -m visionagent.cli skills validate`（id 唯一、端口/参数 schema 合法）
- [ ] `va skills show <id>` 输出正常，JSON Schema 可被 UI 渲染
- [ ] 单测通过、无裸 print、无绝对路径、无 `os.chdir`
- [ ] 产物都在 run 目录内，skipped/cancelled 时不留半成品（或标记 `.partial`）
- [ ] 日志里不出现 api_key、token、绝对家目录
