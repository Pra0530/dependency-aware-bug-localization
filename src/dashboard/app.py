"""Interactive Streamlit Dashboard for Bug Localization & Testcase Recommendation."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when launched via `streamlit run src/dashboard/app.py`
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import streamlit as st

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files
from src.ranker.hybrid_localizer import GraphOnly, HybridAI, IRBaseline, RankedFile
from src.test_recommender.recommender import RecommendedTest, TestRecommender


class Dashboard:
    """Presentation & export helper matching Slide 18 Class Diagram."""

    def __init__(
        self,
        ranked_files: list[RankedFile] | None = None,
        recommended_tests: list[RecommendedTest] | None = None,
    ) -> None:
        self.ranked_files = ranked_files or []
        self.recommended_tests = recommended_tests or []

    def show_results(self) -> dict[str, Any]:
        return {
            "ranked_files": [asdict(r) for r in self.ranked_files],
            "recommended_tests": [asdict(t) for t in self.recommended_tests],
        }

    def export_report(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.show_results(), indent=2), encoding="utf-8")
        return out


def render_streamlit_app() -> None:
    st.set_page_config(
        page_title="Hybrid AI Bug Localization & Testcase Recommender",
        layout="wide",
    )
    st.title("Dependency-Aware Intelligent Bug Localization & Testcase Recommender")
    st.caption("Hybrid AI = Semantic Similarity (Fine-Tuned Transformer) + Dependency Impact (AST/GNN) + Historical Risk (GitPython)")

    with st.sidebar:
        st.header("Configuration")
        repo_path = st.text_input("Repository Path", value="sample_repo")
        strategy = st.selectbox("Localization Strategy", ["Hybrid AI", "IR / Keyword Only", "Graph / ML Only"])
        top_k = st.slider("Top-K Suspect Files", min_value=3, max_value=20, value=5)
        alpha = st.slider("Alpha (Semantic)", 0.0, 1.0, 0.55, 0.05)
        beta = st.slider("Beta (Dependency)", 0.0, 1.0, 0.30, 0.05)
        gamma = st.slider("Gamma (Historical)", 0.0, 1.0, 0.15, 0.05)

    default_bug = (
        "Bearer token expiration check fails to reject expired tokens when token age equals max_age_seconds."
    )
    default_trace = 'File "sample_repo/auth_service.py", line 18, in authenticate_request'

    col1, col2 = st.columns(2)
    with col1:
        bug_desc = st.text_area("Bug Report Description", value=default_bug, height=120)
    with col2:
        stack_trace = st.text_area("Stack Trace (optional)", value=default_trace, height=120)

    if st.button("Analyze, Localize & Recommend", type="primary"):
        repo_dir = Path(repo_path)
        if not repo_dir.exists():
            st.error(f"Repository path not found: {repo_path}")
            return

        with st.spinner("Parsing AST dependency graph and computing Hybrid AI scores..."):
            files = load_python_files(repo_dir)
            dg = DependencyGraph()
            dg.build_from_ast(files)
            hist = extract_git_history_risk(repo_dir, list(files.keys()))
            bug = BugReport(bug_id="UI-BUG", title_desc=bug_desc, stack_trace=stack_trace)

            if strategy == "IR / Keyword Only":
                localizer = IRBaseline()
            elif strategy == "Graph / ML Only":
                localizer = GraphOnly()
            else:
                localizer = HybridAI(alpha_sem=alpha, beta_dep=beta, gamma_hist=gamma)

            ranked = localizer.compute_score(bug, files, dg, hist)
            ranked_fns = localizer.rank_functions(bug, dg, top_k=top_k) if hasattr(localizer, "rank_functions") else []
            recommender = TestRecommender()
            recommender.discover_tests(files)
            tests, reduction = recommender.prioritize_tests(ranked, dg, top_k_files=top_k)

        dash = Dashboard(ranked_files=ranked[:top_k], recommended_tests=tests)

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top-1 Suspect", ranked[0].file_path if ranked else "N/A")
        m2.metric("Graph Edges", len(dg.edges))
        m3.metric("Impacted Tests", f"{len(tests)} / {len(recommender.test_suite)}")
        m4.metric("CI Test Reduction", f"{reduction * 100:.1f}%")

        st.subheader("Ranked Suspect Files")
        df_files = pd.DataFrame([asdict(r) for r in ranked[:top_k]])
        st.dataframe(df_files, use_container_width=True)

        if ranked_fns:
            st.subheader("Function-Level Hotspots")
            st.dataframe(pd.DataFrame([asdict(f) for f in ranked_fns]), use_container_width=True)

        if not df_files.empty:
            st.bar_chart(
                df_files.set_index("file_path")[["semantic_score", "dependency_score", "historical_score"]]
            )

        st.subheader("Prioritized Testcases")
        if tests:
            st.dataframe(pd.DataFrame([asdict(t) for t in tests]), use_container_width=True)
        else:
            st.info("No directly impacted test files discovered in dependency graph.")

        st.download_button(
            "Export JSON Report",
            data=json.dumps(dash.show_results(), indent=2),
            file_name="localization_report.json",
            mime="application/json",
        )

    bench_path = Path("evaluation/benchmark_results.json")
    if bench_path.exists():
        st.divider()
        st.subheader("Benchmark Comparison: Baseline vs Hybrid AI")
        bench = json.loads(bench_path.read_text(encoding="utf-8"))
        if "summary" in bench:
            st.dataframe(pd.DataFrame(bench["summary"]), use_container_width=True)


if __name__ == "__main__":
    render_streamlit_app()
