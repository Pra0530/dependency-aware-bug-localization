"""Generate a narrated 1280x720 step-by-step project walkthrough video (project_walkthrough.mp4)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT_VIDEO = Path("project_walkthrough.mp4")
TMP_DIR = Path("evaluation/video_build")
W, H = 1280, 720


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        if bold
        else ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def draw_scene(
    filename: Path,
    badge: str,
    title: str,
    subtitle: str,
    bullets: list[str],
    accent: tuple[int, int, int] = (56, 189, 248),
    footer: str = "Malla Reddy Engineering College | Hybrid AI Bug Localization & Testcase Recommendation",
) -> None:
    img = Image.new("RGB", (W, H), (15, 23, 42))
    draw = ImageDraw.Draw(img)

    # Top accent bar & card background
    draw.rectangle([0, 0, W, 8], fill=accent)
    draw.rounded_rectangle([48, 42, W - 48, H - 56], radius=18, fill=(30, 41, 59), outline=(51, 65, 85), width=2)

    f_badge = load_font(20, bold=True)
    f_title = load_font(38, bold=True)
    f_sub = load_font(22, bold=False)
    f_bullet = load_font(24, bold=False)
    f_footer = load_font(17, bold=False)

    # Badge pill
    draw.rounded_rectangle([84, 74, 84 + max(180, len(badge) * 14 + 32), 114], radius=10, fill=accent)
    draw.text((100, 82), badge, font=f_badge, fill=(15, 23, 42))

    # Title & subtitle
    draw.text((84, 134), title, font=f_title, fill=(248, 250, 252))
    draw.text((84, 186), subtitle, font=f_sub, fill=(148, 163, 184))
    draw.line([84, 228, W - 84, 228], fill=(71, 85, 105), width=2)

    # Bullets
    y = 258
    for b in bullets:
        draw.ellipse([90, y + 10, 102, y + 22], fill=accent)
        draw.text((118, y), b, font=f_bullet, fill=(226, 232, 240))
        y += 62

    # Footer
    draw.text((84, H - 42), footer, font=f_footer, fill=(100, 116, 139))
    img.save(filename)


def get_audio_duration(audio_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ],
        text=True,
    ).strip()
    return max(3.0, float(out) + 0.5)


def build_video() -> Path:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads(Path("evaluation/benchmark_results.json").read_text(encoding="utf-8"))
    hybrid_row = next((r for r in bench["summary"] if "Fine-Tuned" in r["Strategy"]), bench["summary"][-1])

    scenes = [
        {
            "badge": "OVERVIEW",
            "title": "Dependency-Aware Bug Localization & Test Recommendation",
            "subtitle": "Powered by Hybrid AI: UniXcoder + PyTorch GNN + AST/Tree-sitter + GitPython",
            "bullets": [
                "Problem: Keyword search misses root causes; CI wastes time running all tests",
                "Solution: Fuse semantic code embeddings, call/import graphs, and git history",
                "3-Step Pipeline: Step 1 Analyze -> Step 2 Localize -> Step 3 Recommend",
                "Dataset: 300 cleaned Python bugs from SWE-bench Lite",
            ],
            "accent": (56, 189, 248),
            "narration": (
                "Welcome to Dependency-Aware Intelligent Bug Localization and Testcase Recommendation using Hybrid AI. "
                "Traditional keyword search misses root-cause files, and CI pipelines waste compute running every test. "
                "Our three-step pipeline fuses fine-tuned code semantics, AST dependency graphs, and Git history."
            ),
        },
        {
            "badge": "STEP 1: ANALYZE",
            "title": "AST, Tree-sitter & GitPython Ingestion",
            "subtitle": "Building File-Level & Function-Level Dependency Graphs",
            "bullets": [
                "Parses Python codebases into module and function nodes (file.py::func_name)",
                "Extracts import, call, and class inheritance edges into a NetworkX DiGraph",
                "Computes historical bug-fix churn and co-change risk via GitPython",
                "Captures stack-trace file hints directly from incoming bug reports",
            ],
            "accent": (52, 211, 153),
            "narration": (
                "In Step 1, Analyze, our ingestion engine parses Python source files using AST and Tree-sitter, "
                "building both file-level and function-level dependency graphs in NetworkX, while GitPython extracts historical bug-fix risk."
            ),
        },
        {
            "badge": "STEP 2: LOCALIZE",
            "title": "Fine-Tuned UniXcoder + Joint PyTorch GNN",
            "subtitle": "Bug Score = Alpha * Semantic + Beta * Dependency + Gamma * Historical",
            "bullets": [
                "Backbone: microsoft/unixcoder-base fine-tuned with same-repo hard negatives",
                "Contrastive InfoNCE training loss dropped from 0.381 to 0.133 on 274 triplets",
                "PyTorch GraphPropagationNet + fusion weights trained jointly via MarginRankingLoss",
                "Ranks both top suspect files and exact function-level hotspots",
            ],
            "accent": (167, 139, 250),
            "narration": (
                "In Step 2, Localize, a code-pretrained UniXcoder model fine-tuned with same-repository hard negatives "
                "is fused with a PyTorch Graph Neural Network trained end-to-end with pairwise ranking loss to pinpoint suspect files and functions."
            ),
        },
        {
            "badge": "STEP 3: RECOMMEND",
            "title": "Testcase Recommender, Dashboard & PR Bot",
            "subtitle": "Impact-Driven CI Test Selection & Developer Explainability",
            "bullets": [
                "Traces upstream test suites impacted by top suspect modules via dependency edges",
                "FastAPI REST API (/localize, /recommend, /graph) + Interactive Streamlit Dashboard",
                "GitHub Actions PR Bot comments Top-5 suspects on every Pull Request",
                "Runs only the prioritized pytest subset instead of the full regression suite",
            ],
            "accent": (251, 146, 60),
            "narration": (
                "In Step 3, Recommend, the TestRecommender traces impacted tests through the dependency graph. "
                "Developers explore results in our FastAPI and Streamlit dashboard, while our GitHub Actions PR Bot automatically comments suspect files and runs prioritized tests."
            ),
        },
        {
            "badge": "RESULTS & USES",
            "title": "Verified Benchmarks & Real-World Applications",
            "subtitle": "Evaluated on Held-Out Open-Source Repositories (Flask & Pytest)",
            "bullets": [
                f"Hybrid AI MRR: {hybrid_row['MRR']} (outperforms IR 0.1122 and Graph-only 0.0551)",
                f"CI Efficiency: {hybrid_row['Test Reduction (%)']}% test reduction with {hybrid_row['Fault Coverage (%)']}% fault coverage",
                "Use 1: Faster root-cause triage for large multi-file Python repositories",
                "Use 2: Leaner, cost-effective CI/CD pipelines & automated PR risk review",
            ],
            "accent": (74, 222, 128),
            "narration": (
                "On held-out real-world bugs from Flask and Pytest, Hybrid AI achieved higher Mean Reciprocal Rank than keyword-only and graph-only baselines, "
                "cutting redundant CI tests by over twenty percent while preserving over ninety-two percent fault coverage. "
                "Key uses include rapid root-cause debugging, smarter CI test selection, and automated pull request impact analysis."
            ),
        },
    ]

    segment_paths: list[Path] = []
    for idx, sc in enumerate(scenes):
        png_path = TMP_DIR / f"scene_{idx}.png"
        aiff_path = TMP_DIR / f"scene_{idx}.aiff"
        mp4_path = TMP_DIR / f"scene_{idx}.mp4"

        draw_scene(png_path, sc["badge"], sc["title"], sc["subtitle"], sc["bullets"], sc["accent"])
        subprocess.run(["say", "-o", str(aiff_path), sc["narration"]], check=True)
        dur = get_audio_duration(aiff_path)

        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                str(png_path),
                "-i",
                str(aiff_path),
                "-t",
                f"{dur:.2f}",
                "-c:v",
                "libx264",
                "-tune",
                "stillimage",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "128k",
                "-shortest",
                str(mp4_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        segment_paths.append(mp4_path)

    concat_file = TMP_DIR / "concat.txt"
    concat_file.write_text("\n".join(f"file '{p.resolve()}'" for p in segment_paths), encoding="utf-8")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(OUT_VIDEO),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return OUT_VIDEO


if __name__ == "__main__":
    out = build_video()
    print(f"Generated {out} ({out.stat().st_size / 1024:.1f} KB)")
