"""把文生图产物处理成网页可用的 hero 背景（裁剪 + 压缩）。"""

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "src" / "visionagent" / "server" / "static" / "assets"
SHOTS = ROOT / "docs" / "shots"


def crop_cover(src: Path, dst: Path, size: tuple[int, int], quality: int = 82) -> None:
    img = Image.open(src).convert("RGB")
    tw, th = size
    scale = max(tw / img.width, th / img.height)
    resized = img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS)
    left = (resized.width - tw) // 2
    top = (resized.height - th) // 2
    resized.crop((left, top, left + tw, top + th)).save(dst, "JPEG", quality=quality, optimize=True, progressive=True)
    print(f"{dst.name}: {resized.width}x{resized.height} -> {size[0]}x{size[1]}, {dst.stat().st_size // 1024} KB")


def main() -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    crop_cover(ASSETS / "hero-dark.png", ASSETS / "hero-dark.jpg", (1920, 760), 82)
    crop_cover(ASSETS / "hero-light.png", ASSETS / "hero-light.jpg", (1920, 760), 84)

    # 空状态插画：缩到 900 宽放进文档，供设计说明/README 使用
    SHOTS.mkdir(parents=True, exist_ok=True)
    img = Image.open(ASSETS / "empty-state.png").convert("RGB")
    img.thumbnail((900, 900), Image.LANCZOS)
    img.save(SHOTS / "asset-empty-state.jpg", "JPEG", quality=86, optimize=True)
    print(f"asset-empty-state.jpg: {img.size}, {(SHOTS / 'asset-empty-state.jpg').stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
