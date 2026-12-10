# Dependency-Aware Intelligent Bug Localization and Testcase Recommendation using Hybrid AI

A modular, dependency-aware bug localization and regression test prioritization framework built strictly with the project's Python AI/ML and Graph stack.

## Architecture (3-Step Pipeline)
1. **Analyze (`src/ingestion/`, `src/graph/`)**: Parses Python source files using **AST** and **Tree-sitter**, constructs a module-level **NetworkX** dependency graph (`import`, `call`, `inherit`), and extracts historical bug-fix risk via **GitPython**.
2. **Localize (`src/encoders/`, `src/gnn/`, `src/ranker/`)**: Fuses **Fine-Tuned Transformer** semantic similarity (**PyTorch** + **Transformers**), **PyTorch GCN** dependency propagation, and historical commit risk into a unified **Bug Score**:
   $$\text{Bug Score} = \alpha \cdot \text{Semantic} + \beta \cdot \text{Dependency} + \gamma \cdot \text{Historical}$$
3. **Recommend (`src/test_recommender/`, `src/api/`, `src/dashboard/`)**: Traces impacted testcases through the dependency graph, prioritizes regression tests, and serves results via **FastAPI** and a live **Streamlit** dashboard.

## Dataset
- **SWE-bench Lite** (`data/swebench_lite_clean.json`): 300 real-world Python GitHub issues with ground-truth patches and test suites.
- Contrastive InfoNCE fine-tuning is performed on 274 non-eval issues (`src/encoders/fine_tune.py`), and benchmarked on held-out repositories (`psf/requests`, `pallets/flask`, `pytest-dev/pytest`).

## Quick Start
```bash
# Install dependencies
uv sync

# Run unit & API tests
uv run pytest -v

# Fine-tune semantic encoder
uv run python -m src.encoders.fine_tune

# Run full benchmark (IR vs Graph vs Hybrid AI)
uv run python -m src.evaluation.benchmark

# Start FastAPI server
uv run uvicorn src.api.app:app --reload

# Start Streamlit dashboard
uv run streamlit run src/dashboard/app.py
```

## Project Walkthrough Video, Live Shareable Dashboard & Collaborators
- **Practical Demo Video**: [practical_demo.mp4](https://github.com/Pra0530/dependency-aware-bug-localization/blob/main/practical_demo.mp4) (step-by-step live execution, error-log diagnosis, 13 pytest cases, and dashboard walkthrough).
- **1-Click Public Dashboard Deploy (Streamlit Cloud)**: [Launch / Share Dashboard](https://share.streamlit.io/deploy?repository=Pra0530/dependency-aware-bug-localization&branch=main&mainModule=src/dashboard/app.py)
- **Collaborators**:
  - Praphul Chandra (`@Pra0530` — `praphulragampeta@gmail.com`)
  - Neha Reddy (`@nehareddyyy07` — `nehareddypeduthala@gmail.com`)
  - M. Rahul Chandra (`@mchandra2006` — `mchandra0899@gmail.com`)
  - R. Harini Chandra (`@Harini-Chandra`)
