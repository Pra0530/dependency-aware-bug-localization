"""FastAPI REST API for bug localization, dependency graph inspection, and test recommendation."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.execution.test_runner import run_pytest_and_collect
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_source_files
from src.ranker.hybrid_localizer import GraphOnly, HybridAI, IRBaseline
from src.ranker.ml_ranker import MLOnlyRanker
from src.storage.db import init_db, list_recent_predictions, save_prediction, save_test_run
from src.test_recommender.recommender import TestRecommender


app = FastAPI(
    title="Hybrid AI Bug Localization & Testcase Recommender",
    version="0.1.0",
    description="Dependency-aware bug localization and regression test prioritization API.",
)

WORKSPACE_ROOT = Path(__file__).resolve().parents[2]


def _resolve_safe_repo_path(repo_path: str) -> Path:
    """Prevent path traversal by restricting repo_path inside the workspace root."""
    candidate = (WORKSPACE_ROOT / repo_path).resolve() if not Path(repo_path).is_absolute() else Path(repo_path).resolve()
    try:
        candidate.relative_to(WORKSPACE_ROOT)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Access denied: repo_path must be inside workspace.") from exc
    if not candidate.exists():
        raise HTTPException(status_code=404, detail=f"Repository path not found: {repo_path}")
    return candidate


class LocalizeRequest(BaseModel):
    repo_path: str = Field(default="sample_repo")
    bug_id: str = Field(default="BUG-001")
    title_desc: str
    stack_trace: str = Field(default="")
    strategy: Literal["hybrid", "ir", "graph", "ml"] = Field(default="hybrid")
    top_k: int = Field(default=10, ge=1, le=50)
    alpha_sem: float = Field(default=0.55, ge=0.0, le=1.0)
    beta_dep: float = Field(default=0.30, ge=0.0, le=1.0)
    gamma_hist: float = Field(default=0.15, ge=0.0, le=1.0)
    run_tests: bool = Field(default=False)


class GitHubConnectRequest(BaseModel):
    github_url: str


init_db()


@app.get("/", response_class=HTMLResponse)
def dashboard_home() -> HTMLResponse:
    html_path = Path(__file__).resolve().parent / "static" / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/dataset-summary")
def get_dataset_summary() -> dict:
    summary_path = WORKSPACE_ROOT / "data" / "dataset_summary.json"
    if not summary_path.exists():
        raise HTTPException(status_code=404, detail="Dataset summary not found.")
    return json.loads(summary_path.read_text(encoding="utf-8"))


@app.get("/presets")
def get_repo_presets() -> list[dict]:
    """Return curated real GitHub repo examples + sample_repo for the dashboard."""
    presets: list[dict] = []
    data_path = WORKSPACE_ROOT / "data" / "swebench_lite_clean.json"
    flask_dir = WORKSPACE_ROOT / "data" / "repos" / "pallets__flask"
    if data_path.exists() and flask_dir.exists():
        records = json.loads(data_path.read_text(encoding="utf-8"))
        wanted = {"pallets__flask-4992", "pallets__flask-5063"}
        for rec in records:
            if rec["instance_id"] in wanted:
                presets.append(
                    {
                        "id": rec["instance_id"],
                        "label": f"GitHub: {rec['repo']} ({rec['instance_id']}) — Real Open-Source Bug",
                        "repo_path": "data/repos/pallets__flask",
                        "title_desc": rec["problem_statement"][:1200],
                        "stack_trace": "",
                        "ground_truth": rec["ground_truth_files"],
                    }
                )
    presets.append(
        {
            "id": "sample_repo",
            "label": "Sample Microservice: Auth & Billing (Local Demo)",
            "repo_path": "sample_repo",
            "title_desc": "Bearer token expiration check fails to reject expired tokens when token age equals max_age_seconds.",
            "stack_trace": 'File "sample_repo/auth_service.py", line 18, in authenticate_request',
            "ground_truth": ["token_validator.py"],
        }
    )
    return presets


@app.get("/video/practical_demo.mp4")
def get_demo_video() -> FileResponse:
    video_path = WORKSPACE_ROOT / "practical_demo.mp4"
    if not video_path.exists():
        raise HTTPException(status_code=404, detail="Demo video not found.")
    return FileResponse(path=video_path, media_type="video/mp4")


@app.post("/upload-project")
async def upload_project(file: UploadFile = File(...)) -> dict:
    """Upload a .zip source project and extract safely into data/uploads/."""
    if not file.filename or not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Only .zip project archives are supported.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", Path(file.filename).stem) or "uploaded_project"
    dest = WORKSPACE_ROOT / "data" / "uploads" / safe_name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest.parent / f"{safe_name}.zip"
    zip_path.write_bytes(await file.read())
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                member_path = (dest / member).resolve()
                member_path.relative_to(dest.resolve())
            zf.extractall(dest)
    finally:
        zip_path.unlink(missing_ok=True)
    return {"repo_path": f"data/uploads/{safe_name}", "status": "uploaded"}


@app.post("/connect-github")
def connect_github(req: GitHubConnectRequest) -> dict:
    """Shallow-clone a public GitHub repository URL into data/uploads/."""
    if not re.match(r"^https://github\.com/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(\.git)?/?$", req.github_url.strip()):
        raise HTTPException(status_code=400, detail="Provide a valid https://github.com/<owner>/<repo> URL.")
    repo_name = req.github_url.rstrip("/").removesuffix(".git").split("/")[-1]
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", repo_name)
    dest = WORKSPACE_ROOT / "data" / "uploads" / safe_name
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "25", req.github_url.strip(), str(dest)],
        check=True,
        capture_output=True,
        text=True,
    )
    return {"repo_path": f"data/uploads/{safe_name}", "status": "connected"}


@app.post("/execute-tests")
def execute_tests(repo_path: str = "sample_repo") -> dict:
    """Run pytest on a repository and collect failures + SBFL Ochiai scores."""
    repo_dir = _resolve_safe_repo_path(repo_path)
    report = run_pytest_and_collect(repo_dir)
    save_test_run(repo_path=repo_path, report=report)
    return report.__dict__


@app.get("/history")
def get_history(limit: int = 10) -> list[dict]:
    """Return recent localization predictions persisted in SQLite."""
    return list_recent_predictions(limit=limit)


@app.get("/external-datasets")
def get_external_datasets() -> dict:
    """Return summary of Defects4J, ManySStuBs4J, and BugSwarm datasets."""
    ext_path = WORKSPACE_ROOT / "data" / "external" / "all_datasets_summary.json"
    if not ext_path.exists():
        return {"datasets": []}
    return json.loads(ext_path.read_text(encoding="utf-8"))


@app.post("/localize")
def localize_bug(req: LocalizeRequest) -> dict:
    repo_dir = _resolve_safe_repo_path(req.repo_path)

    files = load_source_files(repo_dir)
    if not files:
        raise HTTPException(status_code=400, detail="No Python or Java source files found in repository.")

    dg = DependencyGraph()
    dg.build_from_ast(files)
    hist = extract_git_history_risk(repo_dir, list(files.keys()))
    bug = BugReport(bug_id=req.bug_id, title_desc=req.title_desc, stack_trace=req.stack_trace)

    sbfl_scores: dict[str, float] | None = None
    if req.run_tests:
        exec_rep = run_pytest_and_collect(repo_dir)
        sbfl_scores = exec_rep.ochiai_scores

    if req.strategy == "ir":
        localizer = IRBaseline()
    elif req.strategy == "graph":
        localizer = GraphOnly()
    elif req.strategy == "ml":
        localizer = MLOnlyRanker()
    else:
        localizer = HybridAI(alpha_sem=req.alpha_sem, beta_dep=req.beta_dep, gamma_hist=req.gamma_hist)

    if isinstance(localizer, HybridAI):
        ranked = localizer.score_modules(bug, files, dg, hist, sbfl_scores=sbfl_scores)[: req.top_k]
    else:
        ranked = localizer.compute_score(bug, files, dg, hist)[: req.top_k]
    return {
        "bug_id": req.bug_id,
        "strategy": req.strategy,
        "ranked_files": [r.__dict__ for r in ranked],
    }


@app.post("/recommend")
def recommend_tests(req: LocalizeRequest) -> dict:
    repo_dir = _resolve_safe_repo_path(req.repo_path)

    files = load_source_files(repo_dir)
    dg = DependencyGraph()
    dg.build_from_ast(files)
    hist = extract_git_history_risk(repo_dir, list(files.keys()))
    bug = BugReport(bug_id=req.bug_id, title_desc=req.title_desc, stack_trace=req.stack_trace)

    sbfl_scores: dict[str, float] | None = None
    exec_report = None
    if req.run_tests:
        exec_report = run_pytest_and_collect(repo_dir)
        sbfl_scores = exec_report.ochiai_scores

    localizer = HybridAI(alpha_sem=req.alpha_sem, beta_dep=req.beta_dep, gamma_hist=req.gamma_hist)
    ranked = localizer.score_modules(bug, files, dg, hist, sbfl_scores=sbfl_scores)
    ranked_fns = localizer.rank_functions(bug, dg, top_k=req.top_k)

    recommender = TestRecommender()
    recommender.discover_tests(files)
    tests, reduction_rate = recommender.prioritize_tests(ranked, dg, top_k_files=min(5, req.top_k))

    if ranked:
        save_prediction(
            bug_id=req.bug_id,
            repo_path=req.repo_path,
            top_file=ranked[0].file_path,
            confidence=ranked[0].total_score,
            ranked_files=[r.__dict__ for r in ranked[: req.top_k]],
            title_desc=req.title_desc,
            stack_trace=req.stack_trace,
        )

    return {
        "bug_id": req.bug_id,
        "ranked_files": [r.__dict__ for r in ranked[: req.top_k]],
        "ranked_functions": [f.__dict__ for f in ranked_fns],
        "recommended_tests": [t.__dict__ for t in tests],
        "total_tests": len(recommender.test_suite),
        "test_reduction_rate": reduction_rate,
        "test_execution": exec_report.__dict__ if exec_report else None,
    }


@app.get("/graph")
def get_dependency_graph(repo_path: str = "sample_repo") -> dict:
    repo_dir = _resolve_safe_repo_path(repo_path)
    files = load_source_files(repo_dir)
    dg = DependencyGraph()
    dg.build_from_ast(files)
    return {
        "nodes": dg.nodes,
        "edges": [e.__dict__ for e in dg.edges],
        "pagerank": dg.pagerank_scores(),
    }


@app.get("/benchmark")
def get_benchmark() -> dict:
    report_path = Path("evaluation/benchmark_results.json")
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Benchmark results not generated yet.")
    return json.loads(report_path.read_text(encoding="utf-8"))
