"""把 docs/manual.md 渲染成控制台内可访问的手册页 `static/manual.html`。

特点：
    - 自动生成侧边目录（h2 章节）+ 锚点，标题可点复制链接
    - 与平台共享主题偏好（localStorage: va-theme），支持明/暗/跟随系统
    - 纯静态单文件：无 CDN、无外部字体，离线可看、可收藏、可打印
"""

from __future__ import annotations

import html
import re
import sys
from datetime import datetime
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "manual.md"
OUT = ROOT / "src" / "visionagent" / "server" / "static" / "manual.html"

_SLUG_STRIP = re.compile(r"[^\w\u4e00-\u9fff\- ]+", re.UNICODE)
_MD_LINK = re.compile(r'href="([^"#][^"]*?)\.md((?:#[^"]*)?)"')


def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text).strip().lower()
    text = _SLUG_STRIP.sub("", text)
    text = re.sub(r"\s+", "-", text).strip("-")
    return text or "section"


def render(md_text: str) -> tuple[str, list[tuple[str, str, str]]]:
    """返回 (正文 HTML, [(level, anchor, 纯文本标题)])。"""
    md = MarkdownIt("commonmark", {"html": False, "linkify": True, "typographer": False})
    md.enable("table")
    md.enable("strikethrough")
    body = md.render(md_text)

    toc: list[tuple[str, str, str]] = []
    used: dict[str, int] = {}

    def add_anchor(match: re.Match) -> str:
        level, inner = match.group(1), match.group(2)
        plain = re.sub(r"<[^>]+>", "", inner)
        plain = html.unescape(plain).strip()
        anchor = slugify(plain)
        if anchor in used:
            used[anchor] += 1
            anchor = f"{anchor}-{used[anchor]}"
        else:
            used[anchor] = 0
        if level == "2":
            toc.append((level, anchor, plain))
        return f'<h{level} id="{anchor}">{inner}<a class="hlink" href="#{anchor}" aria-label="锚点">#</a></h{level}>'

    body = re.sub(r"<h([23])>(.*?)</h\1>", add_anchor, body, flags=re.S)
    # 相对 .md 链接在静态页里不可达 → 转成仓库路径文本提示
    body = _MD_LINK.sub(lambda m: f'href="#" title="见仓库 docs/{Path(m.group(1)).name}.md"', body)
    return body, toc


def build_toc(toc: list[tuple[str, str, str]]) -> str:
    if not toc:
        return ""
    items = ""
    for _level, anchor, title in toc:
        # 标题里已有「1. xxx」编号时去掉，避免与目录序号重复
        label = re.sub(r"^\s*\d+[.、)]\s*", "", title)
        items += f'<li><a href="#{anchor}">{html.escape(label)}</a></li>'
    return f'<nav class="toc" aria-label="章节目录"><div class="toc-head">目录</div><ol>{items}</ol></nav>'


PAGE = """<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="dark light">
<meta name="theme-color" content="#070a11">
<title>Acumen 使用说明书</title>
<script>
  (function () {
    try {
      var q = new URLSearchParams(location.search).get('theme');
      var pref = q || localStorage.getItem('va-theme') || 'auto';
      var light = window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
      var mode = pref === 'light' || pref === 'dark' ? pref : (light ? 'light' : 'dark');
      document.documentElement.setAttribute('data-theme', mode);
      document.documentElement.style.colorScheme = mode;
      var tm = document.querySelector('meta[name="theme-color"]');
      if (tm) tm.setAttribute('content', mode === 'light' ? '#f5f6fa' : '#070a11');
    } catch (e) { /* 忽略 */ }
  })();
</script>
<style>
  @font-face {
    font-family: "VisionAgent Sans";
    src: url("/static/assets/fonts/visionagent-sans.woff2?v=1") format("woff2");
    font-weight: 100 900; font-style: normal; font-display: swap;
  }
  :root, :root[data-theme="dark"] {
    color-scheme: dark;
    --bg: #151112; --panel: #1c1718; --panel-2: #231d1e; --panel-3: #2c2527;
    --border: #3a3032; --border-strong: #5c4d50;
    --text: #f4eeef; --text-2: #d3c7c9; --muted: #b0a2a4; --muted-2: #9a8b8e;
    --accent: #ff8a94; --accent-2: #ff6b7a; --accent-soft: rgba(255,138,148,.13);
    --accent-line: #6e2a33; --accent-grad: linear-gradient(135deg,#c8102e,#e0142f);
    --ok: #76dda2; --warn: #f3c969; --err: #ff7b72; --info: #91bbff;
    --code-bg: #120e0f; --code-text: #d6c9cb; --inline-bg: rgba(255,255,255,.07);
    --shadow: 0 24px 64px rgba(0,0,0,.52);
    --font: "VisionAgent Sans","Noto Sans SC","HarmonyOS Sans SC","MiSans","PingFang SC","Microsoft YaHei",system-ui,sans-serif;
    --mono: "Cascadia Mono","Cascadia Code","JetBrains Mono",Consolas,monospace;
  }
  :root[data-theme="light"] {
    color-scheme: light;
    --bg: #f5f4f4; --panel: #ffffff; --panel-2: #faf8f8; --panel-3: #f2edee;
    --border: #e4dcdd; --border-strong: #b9acae;
    --text: #211a1b; --text-2: #4a3f41; --muted: #6b5d5f; --muted-2: #7a6c6e;
    --accent: #9e0c22; --accent-2: #c8102e; --accent-soft: rgba(179,18,31,.07);
    --accent-line: #efb0b9; --accent-grad: linear-gradient(135deg,#b3121f,#c8102e);
    --ok: #146c43; --warn: #8a4b0f; --err: #dc2626; --info: #175cd3;
    --code-bg: #faf7f7; --code-text: #3b3032; --inline-bg: rgba(15,23,42,.06);
    --shadow: 0 24px 64px rgba(38,22,25,.20);
  }
  *, *::before, *::after { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font: 16px/1.78 var(--font);
    font-synthesis: none; font-optical-sizing: auto; font-kerning: normal;
    -webkit-font-smoothing: antialiased; text-rendering: optimizeLegibility;
    background-image:
      radial-gradient(1000px 520px at 82% -12%, var(--accent-soft), transparent 62%),
      radial-gradient(circle at 1px 1px, rgba(148,163,184,.08) 1px, transparent 0);
    background-size: auto, 26px 26px;
  }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .topbar {
    position: sticky; top: 0; z-index: 20;
    display: flex; align-items: center; gap: 12px;
    padding: 11px 22px;
    background: color-mix(in srgb, var(--bg) 84%, transparent);
    backdrop-filter: blur(14px) saturate(140%);
    border-bottom: 1px solid var(--border);
  }
  .brand { display: flex; align-items: center; gap: 10px; font-weight: 700; letter-spacing: -.01em; }
  .logo {
    width: 28px; height: 28px; display: grid; place-items: center; border-radius: 9px;
    background: var(--accent-grad); color: #fff;
  }
  .logo svg, .logo img { width: 18px; height: 18px; }
  .logo img { width: 100%; height: 100%; border-radius: inherit; object-fit: cover; }
  .topbar .spacer { margin-left: auto; }
  .btn {
    display: inline-flex; align-items: center; gap: 6px;
    padding: 6px 12px; border-radius: 9px;
    border: 1px solid var(--border-strong); background: var(--panel-3);
    color: var(--text); font-size: 13px; cursor: pointer; font-family: inherit;
    white-space: nowrap;
    transition: border-color .2s, background .2s, transform .2s;
  }
  .btn:hover { border-color: var(--accent-line); transform: translateY(-1px); }
  .btn.primary { background: var(--accent-grad); border-color: transparent; color: #fff; }
  .layout {
    display: grid; grid-template-columns: 268px minmax(0, 1fr);
    gap: 30px; max-width: 1220px; margin: 0 auto; padding: 28px 24px 90px;
  }
  .toc {
    position: sticky; top: 74px; align-self: start;
    max-height: calc(100vh - 110px); overflow: auto;
    padding: 14px 14px 16px; border-radius: 14px;
    background: var(--panel); border: 1px solid var(--border); box-shadow: var(--shadow);
    font-size: 13px;
  }
  .toc-head { font-size: 11.5px; letter-spacing: .08em; color: var(--muted-2); text-transform: uppercase; margin-bottom: 8px; }
  .toc ol { margin: 0; padding-left: 0; list-style: none; counter-reset: toc; }
  .toc li { counter-increment: toc; margin: 1px 0; }
  .toc li a {
    display: block; padding: 5px 8px 5px 30px; border-radius: 8px;
    color: var(--muted); position: relative; line-height: 1.45;
  }
  .toc li a::before {
    content: counter(toc); position: absolute; left: 8px;
    color: var(--muted-2); font-variant-numeric: tabular-nums; font-size: 11.5px;
  }
  .toc li a:hover { background: var(--accent-soft); color: var(--text); text-decoration: none; }
  article {
    min-width: 0; padding: 30px 34px 44px;
    background: var(--panel); border: 1px solid var(--border);
    border-radius: 18px; box-shadow: var(--shadow);
  }
  article > h1 {
    font-size: 30px; line-height: 1.3; margin: 0 0 6px; letter-spacing: -.02em;
    background: linear-gradient(120deg, var(--text) 32%, var(--accent) 78%);
    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent;
  }
  h2 {
    font-size: 21px; margin: 40px 0 12px; padding-top: 16px;
    border-top: 1px solid var(--border); scroll-margin-top: 76px; letter-spacing: -.01em;
  }
  article > h2:first-of-type { margin-top: 22px; padding-top: 0; border-top: none; }
  hr + h2 { border-top: none; padding-top: 0; margin-top: 26px; }
  h3 { font-size: 16.5px; margin: 26px 0 8px; scroll-margin-top: 76px; }
  h4 { font-size: 14.5px; margin: 20px 0 6px; color: var(--text-2); }
  p, li { color: var(--text-2); }
  strong { color: var(--text); font-weight: 650; }
  ul, ol { padding-left: 22px; }
  li { margin: 3px 0; }
  hr { border: none; border-top: 1px solid var(--border); margin: 30px 0; }
  .hlink { margin-left: 8px; color: var(--muted-2); font-size: 14px; opacity: 0; transition: opacity .2s; }
  h2:hover .hlink, h3:hover .hlink { opacity: 1; }
  blockquote {
    margin: 14px 0; padding: 10px 14px; border-radius: 10px;
    background: var(--accent-soft); border: 1px solid var(--accent-line);
    color: var(--text-2);
  }
  blockquote p { margin: 0; }
  code {
    font-family: var(--mono); font-size: .88em;
    background: var(--inline-bg); padding: .12em .4em; border-radius: 5px;
  }
  pre {
    position: relative; margin: 12px 0; padding: 14px 16px;
    background: var(--code-bg); border: 1px solid var(--border);
    border-left: 3px solid var(--accent-2);
    border-radius: 11px; overflow: auto; box-shadow: inset 0 1px 0 rgba(255,255,255,.03);
  }
  pre code { background: none; padding: 0; font-size: 12.8px; line-height: 1.65; color: var(--code-text); }
  pre .copy {
    position: absolute; top: 8px; right: 8px; opacity: 0;
    padding: 3px 8px; border-radius: 6px; font-size: 11.5px;
    border: 1px solid var(--border-strong); background: var(--panel); color: var(--muted);
    cursor: pointer; transition: opacity .2s; font-family: var(--font);
  }
  pre:hover .copy { opacity: 1; }
  pre .copy.done { color: var(--ok); border-color: var(--ok); }
  table {
    width: 100%; border-collapse: collapse; margin: 14px 0; font-size: 13.6px;
    border: 1px solid var(--border); border-radius: 12px; overflow: hidden;
  }
  th, td { padding: 9px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { background: var(--panel-3); color: var(--text); font-weight: 600; font-size: 12.8px; white-space: nowrap; }
  tr:last-child td { border-bottom: none; }
  tbody tr:hover { background: var(--accent-soft); }
  kbd {
    font-family: var(--mono); font-size: 11.5px; padding: 1px 6px; border-radius: 5px;
    border: 1px solid var(--border-strong); background: var(--panel-3);
  }
  .foot { margin-top: 34px; padding-top: 16px; border-top: 1px solid var(--border); color: var(--muted-2); font-size: 12.5px; }
  @media (max-width: 980px) {
    .layout { grid-template-columns: minmax(0, 1fr); padding: 18px 12px 70px; }
    .toc { position: static; max-height: none; order: 2; }
    article { padding: 22px 18px 30px; order: 1; }
    article > h1 { font-size: 24px; }
    table { display: block; overflow-x: auto; }
  }
  @media (max-width: 600px) {
    .topbar { padding: 9px 12px; gap: 8px; }
    .topbar .brand { font-size: 13px; }
    .topbar .logo { width: 24px; height: 24px; font-size: 10px; }
    .chip-version { display: none; }
    .btn { padding: 5px 9px; font-size: 12px; border-radius: 8px; }
    .brand-text-long { display: none; }
  }
  @media print {
    .topbar, .toc { display: none; }
    body { background: #fff; color: #000; }
    article { border: none; box-shadow: none; padding: 0; }
    h2 { page-break-after: avoid; }
    pre, table { page-break-inside: avoid; }
  }
</style>
</head>
<body>
<header class="topbar">
  <span class="logo" aria-hidden="true"><img src="/static/assets/brand/acumen-mark-small.svg" alt="" width="28" height="28"></span>
  <span class="brand">Acumen<span class="brand-text-long"> 使用说明书</span></span>
  <span class="chip-version">v0.1.0</span>
  <span class="spacer"></span>
  <button type="button" class="btn" id="theme-btn">切换主题</button>
  <button type="button" class="btn" onclick="window.print()">打印 / 存 PDF</button>
  <a class="btn primary" href="/">返回控制台</a>
</header>

<div class="layout">
  __TOC__
  <article>
    __BODY__
    <div class="foot">本页由 <code>tools/build_manual.py</code> 从 <code>docs/manual.md</code> 生成 · 生成时间 __BUILT_AT__</div>
  </article>
</div>

<script>
  (function () {
    var root = document.documentElement;
    function apply(mode) {
      root.setAttribute('data-theme', mode);
      root.style.colorScheme = mode;
      var tm = document.querySelector('meta[name="theme-color"]');
      if (tm) tm.setAttribute('content', mode === 'light' ? '#f5f6fa' : '#070a11');
    }
    function current() { return root.getAttribute('data-theme') === 'light' ? 'light' : 'dark'; }
    document.getElementById('theme-btn').addEventListener('click', function () {
      var next = current() === 'light' ? 'dark' : 'light';
      apply(next);
      try { localStorage.setItem('va-theme', next); } catch (e) {}
    });

    // 代码块复制
    document.querySelectorAll('pre').forEach(function (pre) {
      var btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'copy';
      btn.textContent = '复制';
      btn.addEventListener('click', function () {
        var code = pre.querySelector('code');
        var text = code ? code.innerText : pre.innerText;
        var done = function () {
          btn.textContent = '已复制';
          btn.classList.add('done');
          setTimeout(function () { btn.textContent = '复制'; btn.classList.remove('done'); }, 1400);
        };
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(done, done);
        } else {
          var ta = document.createElement('textarea');
          ta.value = text; document.body.appendChild(ta); ta.select();
          try { document.execCommand('copy'); } catch (e) {}
          document.body.removeChild(ta); done();
        }
      });
      pre.appendChild(btn);
    });

    // 当前章节高亮
    var links = Array.prototype.slice.call(document.querySelectorAll('.toc a'));
    var targets = links.map(function (a) { return document.getElementById(decodeURIComponent(a.hash.slice(1))); });
    if ('IntersectionObserver' in window) {
      var io = new IntersectionObserver(function (entries) {
        entries.forEach(function (en) {
          if (!en.isIntersecting) return;
          links.forEach(function (a) {
            var on = a.hash.slice(1) === en.target.id;
            a.style.background = on ? 'var(--accent-soft)' : '';
            a.style.color = on ? 'var(--text)' : '';
          });
        });
      }, { rootMargin: '-76px 0px -70% 0px' });
      targets.forEach(function (t) { if (t) io.observe(t); });
    }
  })();
</script>
</body>
</html>
"""


def build_page(text: str) -> str:
    body, toc = render(text)
    return (
        PAGE.replace("__TOC__", build_toc(toc))
        .replace("__BODY__", body)
        .replace("__BUILT_AT__", datetime.now().strftime("%Y-%m-%d %H:%M"))
    )


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="生成 static/manual.html")
    ap.add_argument("--out", default=str(OUT), help="输出路径")
    ap.add_argument("--check", action="store_true",
                    help="只检查已生成文件是否与 manual.md 一致（不一致返回 1）")
    args = ap.parse_args(argv)

    if not SRC.exists():
        print(f"找不到 {SRC}", file=sys.stderr)
        return 1
    text = SRC.read_text(encoding="utf-8")
    page = build_page(text)
    out = Path(args.out)

    if args.check:
        if not out.exists():
            print(f"缺少 {out}，请运行 python tools/build_manual.py")
            return 1
        current = out.read_text(encoding="utf-8")
        # 生成时间每次不同，比较时忽略
        norm = lambda s: re.sub(r"生成时间 [0-9\-: ]+", "", s)
        if norm(current) != norm(page):
            print("manual.html 与 docs/manual.md 不一致，请重新生成：python tools/build_manual.py")
            return 1
        print(f"OK：{out.name} 与 docs/manual.md 一致")
        return 0

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    chapters = len(re.findall(r"<h2 id=", page))
    print(f"已生成 {out}（{chapters} 个章节，{out.stat().st_size // 1024} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
