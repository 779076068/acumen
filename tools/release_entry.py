"""PyInstaller 打包入口。

不能直接把 cli.py 当脚本喂给 PyInstaller：那样它会以 `__main__` 身份运行，
文件里的相对导入（`from .brand import ...`）会报
"attempted relative import with no known parent package"。
这里用绝对导入进入包内入口，保证模块身份正确。
"""

from __future__ import annotations

import sys

from visionagent.cli import main

if __name__ == "__main__":
    sys.exit(main())
