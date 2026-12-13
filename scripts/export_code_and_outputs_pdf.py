"""Render syntax-highlighted code screenshots, terminal outputs, and live UI screenshots into output/project_code_and_outputs.pdf."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pygments import lex
from pygments.lexers import get_lexer_for_filename
from pygments.token import Token


OUT_DIR = Path("output")
SHOT_DIR = OUT_DIR / "screenshots"
PDF_PATH = OUT_DIR / "project_code_and_outputs.pdf"
W, H = 1400, 960
LINES_PER_PAGE = 38


def load_font(size: int, mono: bool = False, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if mono:
        candidates = ["/System/Library/Fonts/Menlo.ttc", "/System/Library/Fonts/Courier.dfont"]
    elif bold:
        candidates = ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    else:
        candidates = ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def token_color(tok: object) -> tuple[int, int, int]:
    if tok in Token.Keyword or tok in Token.Keyword.Namespace:
        return (198, 120, 221)
    if tok in Token.Literal.String or tok in Token.Literal.String.Doc:
        return (152, 195, 121)
    if tok in Token.Comment or tok in Token.Comment.Single:
        return (117, 129, 149)
    if tok in Token.Name.Function or tok in Token.Name.Class:
        return (97, 175, 239)
    if tok in Token.Literal.Number:
        return (209, 154, 102)
    return (220, 223, 228)


def render_code_pages(file_path: Path, page_counter: list[int]) -> list[Image.Image]:
    """Render a source file into one or more syntax-highlighted dark-mode editor PNG pages."""
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    try:
        lexer = get_lexer_for_filename(file_path.name)
    except Exception:
        lexer = get_lexer_for_filename("dummy.py")

    f_hdr = load_font(18, bold=True)
    f_mono = load_font(15, mono=True)
    images: list[Image.Image] = []

    total_chunks = max(1, (len(lines) + LINES_PER_PAGE - 1) // LINES_PER_PAGE)
    for chunk_idx in range(total_chunks):
        start = chunk_idx * LINES_PER_PAGE
        chunk_lines = lines[start : start + LINES_PER_PAGE]
        img = Image.new("RGB", (W, H), (24, 28, 36))
        draw = ImageDraw.Draw(img)

        # Window chrome
        draw.rectangle([0, 0, W, 48], fill=(33, 37, 47))
        for i, col in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            draw.ellipse([20 + i * 22, 17, 32 + i * 22, 29], fill=col)
        title = f"{file_path.as_posix()}  (Page {chunk_idx + 1}/{total_chunks})"
        draw.text((100, 14), title, font=f_hdr, fill=(229, 233, 240))

        y = 66
        for offset, line_str in enumerate(chunk_lines):
            ln_no = start + offset + 1
            draw.text((18, y), f"{ln_no:4d} |", font=f_mono, fill=(92, 99, 112))
            x = 92
            for ttype, tval in lex(line_str[:130], lexer):
                clean = tval.replace("\n", "")
                if not clean:
                    continue
                col = token_color(ttype)
                draw.text((x, y), clean, font=f_mono, fill=col)
                x += int(draw.textlength(clean, font=f_mono))
            y += 22

        page_counter[0] += 1
        png_path = SHOT_DIR / f"code_{page_counter[0]:03d}_{file_path.name}.png"
        img.save(png_path)
        images.append(img)
    return images


def render_text_output_page(title: str, lines: list[str], out_name: str) -> Image.Image:
    img = Image.new("RGB", (W, H), (13, 17, 23))
    draw = ImageDraw.Draw(img)
    f_hdr = load_font(20, bold=True)
    f_mono = load_font(16, mono=True)

    draw.rectangle([0, 0, W, 52], fill=(33, 38, 45))
    draw.text((24, 15), title, font=f_hdr, fill=(240, 246, 252))

    y = 72
    for raw in lines[:38]:
        col = (201, 209, 217)
        if "PASSED" in raw or "passed" in raw or "OK" in raw:
            col = (63, 185, 80)
        elif "FAILED" in raw or "ERROR" in raw:
            col = (255, 123, 114)
        draw.text((28, y), raw[:132], font=f_mono, fill=col)
        y += 22

    img.save(SHOT_DIR / out_name)
    return img


def render_browser_page(shot_path: Path, title: str, out_name: str) -> Image.Image:
    img = Image.new("RGB", (W, H), (240, 232, 216))
    draw = ImageDraw.Draw(img)
    f_hdr = load_font(22, bold=True)
    draw.rectangle([0, 0, W, 56], fill=(110, 122, 82))
    draw.rectangle([0, 56, W, 60], fill=(116, 65, 61))
    draw.text((28, 15), title, font=f_hdr, fill=(250, 246, 238))

    shot = Image.open(shot_path).convert("RGB")
    shot.thumbnail((W - 40, H - 84), Image.Resampling.LANCZOS)
    x = (W - shot.width) // 2
    y = 70 + ((H - 84) - shot.height) // 2
    img.paste(shot, (x, y))
    img.save(SHOT_DIR / out_name)
    return img


def main(browser_shots: list[str]) -> None:
    SHOT_DIR.mkdir(parents=True, exist_ok=True)
    all_pages: list[Image.Image] = []

    # 1. Outputs first (Live Dashboard Screenshots + Pytest + Benchmark)
    titles = [
        "Output 1: Live FastAPI Dashboard — Bug Localizer (pallets/flask)",
        "Output 2: Interactive Dependency Graph (AST & Tree-sitter)",
        "Output 3: Projects Measured, Benchmarks & SQLite History",
        "Output 4: Practical Demo Video & Terms Glossary",
    ]
    for i, shot in enumerate(browser_shots):
        p = Path(shot)
        if p.exists():
            all_pages.append(render_browser_page(p, titles[i] if i < len(titles) else f"Output {i+1}", f"out_ui_{i+1}.png"))

    pytest_txt = (OUT_DIR / "pytest_output.txt").read_text(encoding="utf-8").splitlines() if (OUT_DIR / "pytest_output.txt").exists() else []
    if pytest_txt:
        all_pages.append(render_text_output_page("Output 5: Full Automated Test Suite (uv run pytest -v)", pytest_txt, "out_pytest.png"))

    bench_path = Path("evaluation/benchmark_results.json")
    if bench_path.exists():
        bench_lines = json.dumps(json.loads(bench_path.read_text(encoding="utf-8")), indent=2).splitlines()
        all_pages.append(render_text_output_page("Output 6: Benchmark Results (evaluation/benchmark_results.json)", bench_lines, "out_benchmark.png"))

    # 2. Entire Source & Test Code
    code_files = (
        sorted(Path("src").rglob("*.py"))
        + [Path("src/api/static/index.html")]
        + sorted(Path("tests").rglob("*.py"))
        + [Path(".github/workflows/ci.yml")]
    )
    counter = [0]
    for cf in code_files:
        if cf.exists():
            all_pages.extend(render_code_pages(cf, counter))

    if not all_pages:
        raise RuntimeError("No pages rendered.")

    all_pages[0].save(PDF_PATH, save_all=True, append_images=all_pages[1:], resolution=150.0)
    print(f"Saved {len(all_pages)} pages to {PDF_PATH} ({PDF_PATH.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main(sys.argv[1:])
