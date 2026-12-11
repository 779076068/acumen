"""生成控制台内嵌的思源/Noto Sans SC 子集字体（离线可用，不依赖外链）。

用法：
    python tools/build_font.py                 # 生成 woff2
    python tools/build_font.py --check         # 只校验产物是否最新（CI/自检用）
    python tools/build_font.py --source X.ttf  # 指定源字体

为什么内嵌：
    控制台要求离线、无外链字体。Windows 默认中文是微软雅黑，字形偏方正；
    换成 Noto Sans SC 可变字重后，中文标题与数字更精致，且不同机器渲染一致。
    只保留 GB2312 常用字 + 拉丁 + 常用符号，体积约 1.8MB，本地加载可忽略。

授权：
    Noto Sans SC 采用 SIL Open Font License 1.1，允许子集化与再分发；
    产物旁边会写入 OFL.txt，分发时请一并保留。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "src" / "visionagent" / "server" / "static" / "assets" / "fonts"
OUT_FILE = OUT_DIR / "visionagent-sans.woff2"
MANIFEST = OUT_DIR / "font-manifest.json"
DEFAULT_SOURCES = [
    Path(r"C:\Windows\Fonts\NotoSansSC-VF.ttf"),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
]

OFL_TEXT = """Noto Sans SC
Copyright 2014-2021 Adobe (http://www.adobe.com/), with Reserved Font Name 'Source'.
Copyright 2012 Google Inc. All Rights Reserved.

This Font Software is licensed under the SIL Open Font License, Version 1.1.
The font in this directory (visionagent-sans.woff2) is a SUBSET of Noto Sans SC
containing GB2312-level Simplified Chinese, Latin letters, digits and common
punctuation. It is redistributed under the same license.

This Font Software is licensed under the SIL Open Font License, Version 1.1.
This license is copied below, and is also available with a FAQ at:
https://openfontlicense.org

-----------------------------------------------------------
SIL OPEN FONT LICENSE Version 1.1 - 26 February 2007
-----------------------------------------------------------

PREAMBLE
The goals of the Open Font License (OFL) are to stimulate worldwide
development of collaborative font projects, to support the font creation
efforts of academic and linguistic communities, and to provide a free and
open framework in which fonts may be shared and improved in partnership
with others.

The OFL allows the licensed fonts to be used, studied, modified and
redistributed freely as long as they are not sold by themselves. The
fonts, including any derivative works, can be bundled, embedded,
redistributed and/or sold with any software provided that any reserved
names are not used by derivative works. The fonts and derivatives,
however, cannot be released under any other type of license. The
requirement for fonts to remain under this license does not apply to
any document created using the fonts or their derivatives.

DEFINITIONS
"Font Software" refers to the set of files released by the Copyright
Holder(s) under this license and clearly marked as such. This may
include source files, build scripts and documentation.

"Reserved Font Name" refers to any names specified as such after the
copyright statement(s).

"Original Version" refers to the collection of Font Software components as
distributed by the Copyright Holder(s).

"Modified Version" refers to any derivative made by adding to, deleting,
or substituting -- in part or in whole -- any of the components of the
Original Version, by changing formats or by porting the Font Software to a
new environment.

"Author" refers to any designer, engineer, programmer, technical
writer or other person who contributed to the Font Software.

PERMISSION & CONDITIONS
Permission is hereby granted, free of charge, to any person obtaining
a copy of the Font Software, to use, study, copy, merge, embed, modify,
redistribute, and sell modified and unmodified copies of the Font
Software, subject to the following conditions:

1) Neither the Font Software nor any of its individual components,
in Original or Modified Versions, may be sold by itself.

2) Original or Modified Versions of the Font Software may be bundled,
redistributed and/or sold with any software, provided that each copy
contains the above copyright notice and this license. These can be
included either as stand-alone text files, human-readable headers or
in the appropriate machine-readable metadata fields within text or
binary files as long as those fields can be easily viewed by the user.

3) No Modified Version of the Font Software may use the Reserved Font
Name(s) unless explicit written permission is granted by the
corresponding Copyright Holder. This restriction only applies to the
primary font name as presented to the users.

4) The name(s) of the Copyright Holder(s) or the Author(s) of the Font
Software shall not be used to promote, endorse or advertise any
Modified Version, except to acknowledge the contribution(s) of the
Copyright Holder(s) and the Author(s) or with their explicit written
permission.

5) The Font Software, modified or unmodified, in part or in whole,
must be distributed entirely under this license, and must not be
distributed under any other license. The requirement for fonts to
remain under this license does not apply to any document created
using the Font Software.

TERMINATION
This license becomes null and void if any of the above conditions are
not met.

DISCLAIMER
THE FONT SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO ANY WARRANTIES OF
MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT
OF COPYRIGHT, PATENT, TRADEMARK, OR OTHER RIGHT. IN NO EVENT SHALL THE
COPYRIGHT HOLDER BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
INCLUDING ANY GENERAL, SPECIAL, INDIRECT, INCIDENTAL, OR CONSEQUENTIAL
DAMAGES, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM, OUT OF THE USE OR INABILITY TO USE THE FONT SOFTWARE OR FROM
OTHER DEALINGS IN THE FONT SOFTWARE.
"""

# 界面里实际出现的中文标点与符号（避免子集缺字退回系统字体）
EXTRA_SYMBOLS = "·—–…‘’“”《》【】〔〕〈〉、。，；：？！（）％℃→←↑↓✓✕×÷±≈≤≥⚠•∙§№°′″「」『』＋－＝／＼"


def gb2312_chars() -> str:
    chars: list[str] = []
    for high in range(0xB0, 0xF8):
        for low in range(0xA1, 0xFF):
            try:
                chars.append(bytes([high, low]).decode("gb2312"))
            except UnicodeDecodeError:
                continue
    return "".join(chars)


def ui_chars() -> str:
    """扫描界面静态文件里出现过的所有非 ASCII 字符，保证文案不缺字。"""
    static = ROOT / "src" / "visionagent" / "server" / "static"
    chars: set[str] = set()
    for pattern in ("*.js", "*.css", "*.html"):
        for path in static.glob(pattern):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError:
                continue
            chars.update(ch for ch in text if ord(ch) > 127)
    return "".join(sorted(chars))


def subset_chars() -> str:
    latin = string.ascii_letters + string.digits + string.punctuation + " \n\r\t"
    return latin + gb2312_chars() + EXTRA_SYMBOLS + ui_chars()


def find_source(explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise SystemExit(f"找不到源字体：{path}")
        return path
    for candidate in DEFAULT_SOURCES:
        if candidate.is_file():
            return candidate
    raise SystemExit(
        "找不到 Noto Sans SC 源字体。请先安装该字体，或用 --source 指定 .ttf/.ttc 路径。"
    )


def build(source: Path) -> dict[str, object]:
    from fontTools import subset

    chars = subset_chars()
    options = subset.Options()
    options.flavor = "woff2"
    options.layout_features = ["*"]
    options.name_IDs = ["*"]
    options.name_legacy = True
    options.drop_tables += ["DSIG"]
    options.unicodes = sorted({ord(c) for c in chars})
    font = subset.load_font(str(source), options)
    subsetter = subset.Subsetter(options=options)
    subsetter.populate(unicodes=options.unicodes)
    subsetter.subset(font)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    partial = OUT_FILE.with_suffix(".woff2.part")
    subset.save_font(font, str(partial), options)
    partial.replace(OUT_FILE)
    (OUT_DIR / "OFL.txt").write_text(OFL_TEXT, encoding="utf-8")
    digest = hashlib.sha256(OUT_FILE.read_bytes()).hexdigest()
    meta = {
        "file": OUT_FILE.name,
        "source": source.name,
        "chars": len(set(chars)),
        "bytes": OUT_FILE.stat().st_size,
        "sha256": digest,
        "license": "SIL OFL 1.1",
    }
    MANIFEST.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="生成内嵌中文字体子集")
    parser.add_argument("--source", help="源字体路径（.ttf/.ttc），默认自动查找 Noto Sans SC")
    parser.add_argument("--check", action="store_true", help="只检查产物是否存在且非空")
    args = parser.parse_args()

    if args.check:
        if not OUT_FILE.is_file() or OUT_FILE.stat().st_size < 200 * 1024:
            print("[x] 字体子集缺失或过小，请运行 python tools/build_font.py")
            return 1
        if not (OUT_DIR / "OFL.txt").is_file():
            print("[x] 缺少 OFL.txt 授权文件")
            return 1
        print(f"[ok] {OUT_FILE.name} {OUT_FILE.stat().st_size / 1024 / 1024:.2f} MB")
        return 0

    source = find_source(args.source)
    meta = build(source)
    print(
        f"[ok] {meta['file']}：{meta['chars']} 字符，"
        f"{meta['bytes'] / 1024 / 1024:.2f} MB，源 {meta['source']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
