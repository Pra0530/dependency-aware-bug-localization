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


def render_projects_and_benchmarks_tab() -> None:
    """Display number of projects measured, dataset coverage, and strategy comparison charts."""
    summary_path = Path("data/dataset_summary.json")
    bench_path = Path("evaluation/benchmark_results.json")

    ds_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}

    total_repos = len(ds_summary.get("repos", {}))
    total_bugs = ds_summary.get("total_clean_python", 0)
    eval_repos = len(bench.get("repos", {}))
    eval_bugs = bench.get("evaluated_bugs", 0)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Projects in Dataset", total_repos)
    c2.metric("Cleaned Python Bugs", total_bugs)
    c3.metric("Projects Benchmarked", eval_repos)
    c4.metric("Bugs Evaluated", eval_bugs)

    if ds_summary.get("repos"):
        st.subheader("Dataset Coverage Across Open-Source Projects (SWE-bench Lite)")
        ds_df = pd.DataFrame(
            [{"Project": k, "Bug Count": v} for k, v in ds_summary["repos"].items()]
        ).set_index("Project")
        st.bar_chart(ds_df)

    if bench.get("repos"):
        st.subheader("Held-Out Projects Measured in Benchmark")
        eval_df = pd.DataFrame(
            [{"Project": k, "Evaluated Bugs": v} for k, v in bench["repos"].items()]
        )
        st.dataframe(eval_df, use_container_width=True)

    if bench.get("summary"):
        st.subheader("Strategy Comparison: IR vs Graph vs Hybrid AI")
        df_bench = pd.DataFrame(bench["summary"])
        st.dataframe(df_bench, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Top-K Localization Accuracy (%)")
            st.bar_chart(df_bench.set_index("Strategy")[["Top-1", "Top-5", "Top-10"]])
        with col_b:
            st.caption("MRR & MAP Ranking Quality")
            st.bar_chart(df_bench.set_index("Strategy")[["MRR", "MAP"]])

        st.caption("CI Efficiency: Test Reduction (%) vs Fault Coverage (%)")
        st.bar_chart(df_bench.set_index("Strategy")[["Test Reduction (%)", "Fault Coverage (%)"]])


def render_terms_glossary_tab() -> None:
    """Display clear definitions of all project metrics, formulas, and terms."""
    st.subheader("Bug Score Formula")
    st.latex(r"\text{Bug Score} = \alpha_{\text{sem}} \cdot \text{Semantic} + \beta_{\text{dep}} \cdot \text{Dependency} + \gamma_{\text{hist}} \cdot \text{Historical}")
    st.markdown(
        "- **Learned Fusion Weights (`models/trained_gnn_fusion.pt`)**: "
        "`alpha_sem = 0.6526`, `beta_dep = 0.2841`, `gamma_hist = 0.0632`."
    )

    terms = [
        ("Top-K Accuracy (Top-1 / Top-5 / Top-10)", "Percentage of bugs where at least one true root-cause file appears in the top K ranked predictions."),
        ("MRR (Mean Reciprocal Rank)", "Average of 1 / rank of the first true buggy file across all evaluated bugs. Higher is better (max 1.0)."),
        ("MAP (Mean Average Precision)", "Mean precision across all true buggy files per bug report, rewarding models that rank multiple faulty files near the top."),
        ("Test Reduction Rate (%)", "Percentage of total repository test files safely skipped by running only dependency-impacted tests."),
        ("Fault Coverage (%)", "Percentage of ground-truth failing test files included in the recommended test subset."),
        ("Semantic Score (UniXcoder)", "Cosine similarity between the bug report and AST-summarized source code using fine-tuned microsoft/unixcoder-base + TF-IDF."),
        ("Dependency Score (PyTorch GNN)", "Fault likelihood propagated across AST/Tree-sitter import, call, and inheritance edges via GraphPropagationNet."),
        ("Historical Risk (GitPython)", "Normalized bug-fix commit churn frequency per module extracted from Git history."),
    ]
    st.subheader("Metrics & Architecture Glossary")
    st.table(pd.DataFrame(terms, columns=["Term", "Definition"]))


def render_streamlit_app() -> None:
    st.set_page_config(
        page_title="Hybrid AI Bug Localization & Testcase Recommender",
        layout="wide",
    )
    st.title("Dependency-Aware Intelligent Bug Localization & Testcase Recommender")
    st.caption(
        "Hybrid AI = Semantic Similarity (Fine-Tuned UniXcoder) + Dependency Impact (AST/GNN) + Historical Risk (GitPython)"
    )

    tab_live, tab_projects, tab_terms, tab_video = st.tabs(
        [
            "Live Localizer & Recommender",
            "Projects Measured & Benchmarks",
            "Terms & Formula Glossary",
            "Practical Demo Video",
        ]
    )

    with tab_live:
        with st.sidebar:
            st.header("Configuration")
            repo_path = st.text_input("Repository Path", value="sample_repo")
            strategy = st.selectbox("Localization Strategy", ["Hybrid AI", "IR / Keyword Only", "Graph / ML Only"])
            top_k = st.slider("Top-K Suspect Files", min_value=3, max_value=20, value=5)
            alpha = st.slider("Alpha (Semantic)", 0.0, 1.0, 0.65, 0.05)
            beta = st.slider("Beta (Dependency)", 0.0, 1.0, 0.28, 0.05)
            gamma = st.slider("Gamma (Historical)", 0.0, 1.0, 0.07, 0.05)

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
            else:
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

    with tab_projects:
        render_projects_and_benchmarks_tab()

    with tab_terms:
        render_terms_glossary_tab()

    with tab_video:
        st.subheader("Practical Working Video Walkthrough")
        st.caption("Step-by-step execution, live pytest cases, error-log tracing, and dashboard demo.")
        video_path = Path("practical_demo.mp4")
        if video_path.exists():
            st.video(str(video_path))
        else:
            st.info("practical_demo.mp4 not found in workspace.")


if __name__ == "__main__":
    render_streamlit_app()
