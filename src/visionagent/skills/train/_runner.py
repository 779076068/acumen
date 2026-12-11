"""训练子进程入口：`python -m visionagent.skills.train._runner --config <json>`。

为什么用子进程：
- Ultralytics/Torch 训练会改全局随机种子、占用显存、抛 SystemExit，放在父进程里
  会污染工作流引擎（同进程还要跑别的 skill）；
- 子进程被 kill 后显存/句柄由 OS 回收，父进程能干净地超时/取消。

父子约定（全部写在 ctx.out_dir() 内，父进程只读不写）：
- `status.json`：子进程用原子写回传 `{state, epoch, epochs, error, updated_at}`，
  父进程轮询它判断“是否已经进入训练 / 是否报错”；
- `results.csv`：Ultralytics 自己写的逐 epoch 指标，父进程轮询它做进度与最终指标；
- 进程 stdout/stderr 由父进程重定向到文件，最后取尾部 200 行写 log.txt。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any


def _write_status(path: Path, payload: dict[str, Any]) -> None:
    """原子写 status.json：先写 .tmp 再 replace，避免父进程读到半截 JSON。"""
    payload = dict(payload)
    payload["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    tmp = path.parent / (path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        try:
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        except OSError:
            pass


def _make_epoch_callback(status_path: Path, epochs: int):
    """Ultralytics 回调：每个 epoch 结束时刷新 status.json。"""

    def _on_epoch(trainer: Any) -> None:
        try:
            epoch = int(getattr(trainer, "epoch", 0)) + 1
        except Exception:  # pragma: no cover - 防御性
            epoch = 0
        total = int(getattr(trainer, "epochs", epochs) or epochs)
        _write_status(status_path, {"state": "running", "epoch": epoch, "epochs": total})

    return _on_epoch


def run(config: dict[str, Any]) -> int:
    """执行一次训练；返回进程退出码。"""
    out_dir = Path(config["out_dir"])
    runs_dir = Path(config["runs_dir"])
    status_path = out_dir / "status.json"
    epochs = int(config.get("params", {}).get("epochs", 0) or 0)
    _write_status(status_path, {"state": "starting", "epoch": 0, "epochs": epochs})

    # 把 ultralytics 的配置目录也指到本次产物内，避免写用户全局配置
    os.environ.setdefault("YOLO_CONFIG_DIR", str(out_dir / "ultralytics_cfg"))
    try:
        import ultralytics  # noqa: F401  延迟导入：只有子进程才需要 torch
    except Exception as exc:
        _write_status(status_path, {
            "state": "error", "epoch": 0, "epochs": epochs,
            "error": f"缺少依赖 ultralytics：{exc}",
        })
        print(f"[runner] 缺少依赖 ultralytics：{exc}", file=sys.stderr)
        return 2

    try:
        from ultralytics import settings  # type: ignore

        # 双保险：project 参数已显式指向 runs_dir，这里再改默认值，防止某些版本忽略 project
        settings.update({"runs_dir": str(runs_dir)})
    except Exception:
        pass

    try:
        model = ultralytics.YOLO(str(config["base_model"]))
        add_callback = getattr(model, "add_callback", None)
        if callable(add_callback):
            for event in ("on_train_start", "on_train_epoch_end"):
                try:
                    add_callback(event, _make_epoch_callback(status_path, epochs))
                except Exception:
                    pass
        kwargs = dict(config.get("train_kwargs") or {})
        model.train(**kwargs)
        _write_status(status_path, {"state": "done", "epoch": epochs, "epochs": epochs})
        return 0
    except SystemExit as exc:  # ultralytics 某些错误直接 SystemExit
        _write_status(status_path, {
            "state": "error", "epoch": 0, "epochs": epochs,
            "error": f"训练被终止（SystemExit: {exc}）",
            "traceback": traceback.format_exc()[-4000:],
        })
        traceback.print_exc()
        return int(getattr(exc, "code", 1) or 1)
    except BaseException as exc:  # noqa: BLE001 - 子进程要把所有异常回传父进程
        _write_status(status_path, {
            "state": "error", "epoch": 0, "epochs": epochs,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-4000:],
        })
        traceback.print_exc()
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="visionagent.skills.train._runner",
                                    description="VisionAgent 训练子进程入口（一般由 train.yolo 启动）")
    parser.add_argument("--config", required=True, help="父进程写好的 JSON 配置路径")
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    try:
        config = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[runner] 读取配置失败：{cfg_path}：{exc}", file=sys.stderr)
        return 2
    return run(config)


if __name__ == "__main__":  # pragma: no cover - 只能作为子进程运行
    sys.exit(main())
