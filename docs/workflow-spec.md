# 工作流 DSL 参考（v0.1）

## 1. 完整示例

```yaml
apiVersion: visionagent/v1
kind: Workflow
name: yolo-prelabel
title: YOLO 预标注 → 校验 → 可视化
version: 1.0.0
description: 用已有 YOLO 权重对图片目录批量预标注，校验后出总览图与报告
tags: [autolabel, yolo]

inputs:
  images: {type: image_dir, required: true, description: 原始图片目录}
  model:  {type: model, required: false, default: yolo11n.pt}
  classes: {type: json, required: false, default: null}

params:
  conf: 0.25
  iou: 0.45

steps:
  - id: scan
    skill: dataset.scan
    with:
      source: "${inputs.images}"
    params: {recursive: true, dedupe: true}

  - id: detect
    skill: autolabel.yolo
    with:
      images: "${steps.scan.outputs.images}"
      model: "${inputs.model}"
    params:
      conf: "${params.conf}"
      iou: "${params.iou}"
      class_names: "${inputs.classes}"
      save_preview: true
    retry: {max_attempts: 2, delay_s: 2}
    timeout_s: 3600

  - id: check
    skill: label.validate
    with: {labels: "${steps.detect.outputs.labels}"}
    continue_on_error: true

  - id: review
    skill: agent.review
    when: "${params.review == true}"
    with: {labels: "${steps.detect.outputs.labels}", images: "${steps.scan.outputs.images}"}

  - id: report
    skill: viz.report
    with:
      images: "${steps.scan.outputs.images}"
      labels: "${steps.detect.outputs.labels}"
      preview: "${steps.detect.outputs.preview}"

outputs:
  labels: "${steps.detect.outputs.labels}"
  preview: "${steps.detect.outputs.preview}"
  report: "${steps.report.outputs.html}"
```

## 2. 表达式

- **整值引用**：`"${steps.detect.outputs.labels}"` → 原样返回对象（Artifact/dict/list）。
- **字符串插值**：`"run-${run.id}-${params.name}"` → 拼接为字符串。
- **可用命名空间**：`inputs.*`、`params.*`、`steps.<id>.outputs.<port>`、`steps.<id>.status`、`steps.<id>.metrics.*`、`run.id`、`run.dir`、`env.*`。
- **运算**：`+ - * / % **`、比较、`and/or/not`、`in`、三元 `a if cond else b`、下标 `x[0]`、`len()/min()/max()/sum()/round()/int()/float()/str()/bool()/sorted()/any()/all()`。
- **禁止**：属性调用、lambda、import、赋值、生成器；属性访问仅限 mapping key（无 `__class__` 之类）。
- 求值失败 → 编译期（可静态判定时）或运行期报 `ExpressionError`，含表达式原文与可用变量。

## 3. 步骤字段

| 字段 | 类型 | 说明 |
|---|---|---|
| `id` | str | 必填，`^[a-z][a-z0-9_]*$`，工作流内唯一 |
| `skill` | str | 必填（内置控制步骤除外），必须是已注册 skill |
| `with` | map | 输入端口绑定，key 必须存在于 skill 的 Inputs |
| `params` | map | 参数覆盖，最终与默认值合并后按 Params 模型校验 |
| `needs` | list[str] | 显式依赖（通常自动从 `${steps.x...}` 推断，用于纯副作用顺序） |
| `when` | str | 布尔表达式，false 时跳过（状态 `skipped`，下游若依赖其输出则失败） |
| `foreach` | object | 批处理，见下 |
| `retry` | object | `{max_attempts, delay_s, backoff, jitter}` |
| `timeout_s` | int | 单步超时 |
| `continue_on_error` | bool | 失败后继续（下游引用其输出会得到 `null` 并记 warning） |
| `name` / `notes` | str | 展示名 / 备注（不影响执行） |

## 4. foreach 批处理

```yaml
  - id: label_each
    skill: autolabel.vlm
    foreach:
      items: "${steps.scan.outputs.images}"   # 列表表达式
      as: image                               # 迭代变量名，默认 item
      concurrency: 4                          # 并发度，默认 1
      collect: list                           # list | dict（dict 需 key 表达式）
      key: "${image.name}"
    with:
      image: "${image}"
      classes: "${inputs.classes}"
```

- 迭代变量在 `with` / `params` / `when` 中可用，并额外提供 `${index}`。
- 输出聚合：`collect: list` → 各次 `outputs` 按声明顺序组成列表（`outputs.labels` 为 list[Artifact]）。
- 单次失败：默认整步失败；`continue_on_error: true` 时记录失败项并继续，`outputs` 中失败位置为 `null`，`warnings` 汇总。

## 5. 执行语义

1. **编译期**：skill 存在性 → 端口名合法 → 类型兼容（warning 级）→ 引用存在 → 环检测 → `when` 表达式静态解析。
2. **调度**：默认按拓扑序串行；`execution.mode: parallel` + `execution.max_workers: N` 时，就绪节点并发执行（线程池）。
3. **状态机**：`pending → running → succeeded | failed | skipped | cancelled`；重试期间保持 running 并记录 `attempts`。
4. **续跑**：`va run f.yaml --resume <run_id>`；成功且 `input_hash` 未变的步骤标记 `cached` 并复用输出。
5. **失败传播**：默认下游不再执行（标记 `skipped`）；`continue_on_error` 例外。
6. **取消**：Ctrl+C / API `POST /runs/{id}/cancel` → 当前步骤收到 `CancelledError`，剩余步骤 `cancelled`。

## 6. 运行目录与产物

```
runs/<run_id>/
├─ run.json      # 工作流源码、解析后 inputs/params、环境、状态、耗时
├─ events.jsonl  # 事件流（run/step/artifact/progress/log）
├─ run.log
├─ steps/<id>/state.json, out/…
└─ outputs.json
```

事件示例：
```json
{"ts": "...", "type": "step.finished", "run_id": "...", "step_id": "detect",
 "status": "succeeded", "duration_s": 12.4,
 "metrics": {"images": 120}, "artifacts": [{"kind": "label_set", "path": "...", "sha256": "..."}]}
```

## 7. 内置工作流（`config/workflows/`）

| 文件 | 用途 |
|---|---|
| `quick-prelabel.yaml` | 图片目录 → YOLO 预标注 → 总览图（最小闭环） |
| `vlm-bootstrap.yaml` | 无模型冷启动：VLM 打伪标签 → 校验 → 训练集 |
| `train-from-labels.yaml` | 标签 → 划分 → 训练 → 导出 ONNX → 评估 |
| `audit-labels.yaml` | 已有标签体检：统计/可视化/异常清单/报告 |
| `agent-plan.yaml` | 自然语言 → 工作流草案（Agent 入口） |
