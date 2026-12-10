"""Phase 2 ML Ranker: RandomForestClassifier over AST, Graph, Git, Lexical, and Semantic features."""

from __future__ import annotations

import ast
import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import joblib
import networkx as nx
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.encoders.semantic_encoder import TFIDFEncoder, TransformerSemanticEncoder
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files

if TYPE_CHECKING:
    from src.ranker.hybrid_localizer import RankedFile


RF_MODEL_PATH = Path("models/rf_bug_predictor.joblib")
SWEBENCH_DATA_PATH = Path("data/swebench_lite_clean.json")
REPOS_DIR = Path("data/repos")

FEATURE_NAMES = [
    "lines_of_code",
    "function_class_count",
    "comment_docstring_ratio",
    "in_degree",
    "out_degree",
    "pagerank",
    "git_risk",
    "lex_score",
    "sem_score",
]


def _count_ast_symbols_and_docstring_lines(source: str) -> tuple[int, int]:
    """Count class/function definitions and docstring lines using Python AST."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return 0, 0

    symbol_count = 0
    docstring_lines = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            symbol_count += 1
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                doc_node = node.body[0]
                start = getattr(doc_node, "lineno", None)
                end = getattr(doc_node, "end_lineno", None)
                if start is not None and end is not None and end >= start:
                    docstring_lines += end - start + 1
                else:
                    docstring_lines += len(doc_node.value.value.splitlines())
    return symbol_count, docstring_lines


def extract_code_features(
    file_path: str,
    source: str,
    dep_graph: DependencyGraph,
    sem_score: float,
    lex_score: float,
    hist_risk: float,
    sbfl_score: float = 0.0,
    pagerank_map: dict[str, float] | None = None,
) -> np.ndarray:
    """Extract a 9-element feature vector for ML bug prediction.

    Features:
        0: lines of code
        1: function/class count
        2: comment/docstring ratio
        3: graph in-degree
        4: graph out-degree
        5: graph PageRank
        6: git historical risk
        7: lexical TF-IDF score
        8: semantic Transformer score
    """
    _ = sbfl_score  # Accepted in signature for callers; 9-element vector per spec.
    lines = source.splitlines()
    loc = float(len(lines))
    symbol_count, docstring_lines = _count_ast_symbols_and_docstring_lines(source)
    comment_lines = sum(1 for ln in lines if ln.lstrip().startswith("#"))
    comment_docstring_ratio = min(1.0, (comment_lines + docstring_lines) / max(loc, 1.0))

    graph = dep_graph.graph
    if file_path in graph:
        in_deg = float(graph.in_degree(file_path))
        out_deg = float(graph.out_degree(file_path))
    else:
        in_deg = 0.0
        out_deg = 0.0

    if pagerank_map is not None:
        pr = float(pagerank_map.get(file_path, 0.0))
    elif graph.number_of_nodes() > 0:
        try:
            pr = float(nx.pagerank(graph).get(file_path, 0.0))
        except Exception:
            pr = 0.0
    else:
        pr = 0.0

    return np.array(
        [
            loc,
            float(symbol_count),
            float(comment_docstring_ratio),
            in_deg,
            out_deg,
            pr,
            float(hist_risk),
            float(lex_score),
            float(sem_score),
        ],
        dtype=np.float64,
    )


class MLOnlyRanker:
    """RandomForestClassifier-based bug probability predictor over 9 code/graph/IR features."""

    def __init__(
        self,
        model_path: Path = RF_MODEL_PATH,
        encoder: TransformerSemanticEncoder | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        self.encoder = encoder
        self.lexical_encoder = TFIDFEncoder()
        self.model: RandomForestClassifier | None = None
        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, RandomForestClassifier):
                    self.model = loaded
            except Exception:
                self.model = None

    def predict_file_probabilities(
        self,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        sem_scores: dict[str, float],
        lex_scores: dict[str, float],
        historical_risk: dict[str, float] | None = None,
        sbfl_scores: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Predict P(buggy) for every file in ``files``."""
        if not files:
            return {}

        file_paths = sorted(files.keys())
        hist_map = historical_risk or {}
        sbfl_map = sbfl_scores or {}

        pagerank_map: dict[str, float] = {}
        if dep_graph.graph.number_of_nodes() > 0:
            try:
                pagerank_map = nx.pagerank(dep_graph.graph)
            except Exception:
                pagerank_map = {}

        features = np.vstack(
            [
                extract_code_features(
                    file_path=fp,
                    source=files[fp],
                    dep_graph=dep_graph,
                    sem_score=float(sem_scores.get(fp, 0.0)),
                    lex_score=float(lex_scores.get(fp, 0.0)),
                    hist_risk=float(hist_map.get(fp, 0.0)),
                    sbfl_score=float(sbfl_map.get(fp, 0.0)),
                    pagerank_map=pagerank_map,
                )
                for fp in file_paths
            ]
        )

        if self.model is not None:
            probs = self.model.predict_proba(features)
            classes = list(self.model.classes_)
            if 1 in classes:
                pos_idx = classes.index(1)
                return {fp: float(probs[i, pos_idx]) for i, fp in enumerate(file_paths)}
            return {fp: float(probs[i, -1]) for i, fp in enumerate(file_paths)}

        # Graceful fallback if model file is not yet trained
        return {
            fp: float(
                0.50 * sem_scores.get(fp, 0.0)
                + 0.30 * lex_scores.get(fp, 0.0)
                + 0.20 * hist_map.get(fp, 0.0)
            )
            for fp in file_paths
        }

    def compute_score(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
        sbfl_scores: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        """Score and rank non-test files using the RandomForest bug predictor."""
        from src.ranker.hybrid_localizer import RankedFile, _humanize_file_label

        if self.encoder is None:
            self.encoder = TransformerSemanticEncoder()

        all_paths = sorted(files.keys())
        source_paths = [fp for fp in all_paths if "test" not in fp.lower()]
        if not source_paths:
            source_paths = all_paths

        docs = [f"{fp}\n{files[fp]}" for fp in all_paths]
        dense_arr = self.encoder.score_documents(bug_report.full_text(), docs)
        lex_arr = self.lexical_encoder.score_documents(bug_report.full_text(), docs)
        if len(dense_arr) > 1 and float(np.ptp(dense_arr)) > 1e-6:
            dense_arr = (dense_arr - float(np.min(dense_arr))) / float(np.ptp(dense_arr))
        if len(lex_arr) > 1 and float(np.ptp(lex_arr)) > 1e-6:
            lex_arr = (lex_arr - float(np.min(lex_arr))) / float(np.ptp(lex_arr))

        sem_map = {fp: float(dense_arr[i]) for i, fp in enumerate(all_paths)}
        lex_map = {fp: float(lex_arr[i]) for i, fp in enumerate(all_paths)}
        probs = self.predict_file_probabilities(
            files=files,
            dep_graph=dep_graph,
            sem_scores=sem_map,
            lex_scores=lex_map,
            historical_risk=historical_risk,
            sbfl_scores=sbfl_scores,
        )
        hist_map = historical_risk or {}

        ranked: list[RankedFile] = []
        for fp in source_paths:
            p_bug = float(probs.get(fp, 0.0))
            d_name, d_sum = _humanize_file_label(fp, files.get(fp, ""))
            ranked.append(
                RankedFile(
                    file_path=fp,
                    total_score=round(p_bug, 6),
                    semantic_score=round(sem_map.get(fp, 0.0), 6),
                    dependency_score=0.0,
                    historical_score=round(float(hist_map.get(fp, 0.0)), 6),
                    neighbors=dep_graph.get_neighbors(fp),
                    display_name=d_name,
                    summary=d_sum,
                    ml_score=round(p_bug, 6),
                    sbfl_score=round(float((sbfl_scores or {}).get(fp, 0.0)), 6),
                )
            )
        ranked.sort(key=lambda r: r.total_score, reverse=True)
        return ranked


def _normalize_scores(arr: np.ndarray) -> np.ndarray:
    """Min-max normalize a 1D score array when range is non-trivial."""
    if len(arr) > 1 and float(np.ptp(arr)) > 1e-6:
        return (arr - float(np.min(arr))) / float(np.ptp(arr))
    return arr


def _collect_repo_examples(
    repo_dir: Path | str,
    bug_cases: list[tuple[BugReport, set[str]]],
    encoder: TransformerSemanticEncoder,
    lexical: TFIDFEncoder,
    rng: random.Random,
    max_negatives_per_bug: int = 25,
) -> tuple[list[np.ndarray], list[int]]:
    """Extract labeled 9-element feature vectors from a repository and its bug reports."""
    files = load_python_files(repo_dir)
    if not files:
        return [], []

    dg = DependencyGraph()
    dg.build_from_ast(files)
    all_paths = sorted(files.keys())
    hist = extract_git_history_risk(repo_dir, all_paths, max_commits=100)
    pagerank_map = nx.pagerank(dg.graph) if dg.graph.number_of_nodes() > 0 else {}
    docs = [f"{fp}\n{files[fp][:2500]}" for fp in all_paths]

    X_rows: list[np.ndarray] = []
    y_rows: list[int] = []

    for bug, gt_set in bug_cases:
        valid_gt = {fp for fp in gt_set if fp in files}
        if not valid_gt:
            continue

        dense = _normalize_scores(encoder.score_documents(bug.full_text(), docs))
        lex = _normalize_scores(lexical.score_documents(bug.full_text(), docs))

        pos_files = sorted(valid_gt)
        neg_candidates = [fp for fp in all_paths if fp not in valid_gt and "test" not in fp.lower()]
        if len(neg_candidates) > max_negatives_per_bug:
            neg_files = rng.sample(neg_candidates, k=max_negatives_per_bug)
        else:
            neg_files = neg_candidates

        idx_map = {fp: i for i, fp in enumerate(all_paths)}
        for label, group in ((1, pos_files), (0, neg_files)):
            for fp in group:
                idx = idx_map[fp]
                feat = extract_code_features(
                    file_path=fp,
                    source=files[fp],
                    dep_graph=dg,
                    sem_score=float(dense[idx]),
                    lex_score=float(lex[idx]),
                    hist_risk=float(hist.get(fp, 0.0)),
                    sbfl_score=0.0,
                    pagerank_map=pagerank_map,
                )
                X_rows.append(feat)
                y_rows.append(label)

    return X_rows, y_rows


def train_random_forest(
    output_path: Path = RF_MODEL_PATH,
    swebench_path: Path = SWEBENCH_DATA_PATH,
    repos_dir: Path = REPOS_DIR,
    n_estimators: int = 150,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train RandomForestClassifier on SWE-bench_Lite + pallets/flask + sample_repo features."""
    encoder = TransformerSemanticEncoder()
    lexical = TFIDFEncoder()
    rng = random.Random(random_state)

    X_all: list[np.ndarray] = []
    y_all: list[int] = []

    # 1. Real SWE-bench_Lite bugs (pallets/flask and any locally cloned SWE-bench repos)
    if swebench_path.exists():
        records = json.loads(swebench_path.read_text(encoding="utf-8"))
        by_repo: dict[str, list[tuple[BugReport, set[str]]]] = {}
        for rec in records:
            repo_slug = rec.get("repo", "")
            local_dir = repos_dir / repo_slug.replace("/", "__")
            if local_dir.exists():
                bug = BugReport(
                    bug_id=rec["instance_id"],
                    title_desc=rec.get("problem_statement", "")[:1500],
                )
                gt = set(rec.get("ground_truth_files", []))
                by_repo.setdefault(repo_slug, []).append((bug, gt))

        for repo_slug, cases in by_repo.items():
            local_dir = repos_dir / repo_slug.replace("/", "__")
            x_repo, y_repo = _collect_repo_examples(local_dir, cases, encoder, lexical, rng)
            X_all.extend(x_repo)
            y_all.extend(y_repo)

    # 2. Local sample_repo bug-vs-nonbug examples
    sample_dir = Path("sample_repo")
    if sample_dir.exists():
        sample_cases = [
            (
                BugReport(
                    bug_id="SAMPLE-AUTH-01",
                    title_desc="Bearer token expiration check allows expired tokens when age equals max_age_seconds",
                    stack_trace='File "sample_repo/auth_service.py", line 18, in authenticate_request',
                ),
                {"token_validator.py", "auth_service.py"},
            ),
            (
                BugReport(
                    bug_id="SAMPLE-BILLING-01",
                    title_desc="Invoice calculation fails for discounted subscription tiers in billing service",
                ),
                {"billing_service.py"},
            ),
        ]
        x_sample, y_sample = _collect_repo_examples(sample_dir, sample_cases, encoder, lexical, rng)
        X_all.extend(x_sample)
        y_all.extend(y_sample)

    if not X_all:
        raise RuntimeError("No training examples found for RandomForestClassifier.")

    X_mat = np.vstack(X_all)
    y_vec = np.array(y_all, dtype=np.int64)

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=8,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_mat, y_vec)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, output_path)

    return {
        "n_samples": int(len(y_vec)),
        "n_positives": int(np.sum(y_vec == 1)),
        "n_negatives": int(np.sum(y_vec == 0)),
        "feature_importances": {
            name: round(float(imp), 4)
            for name, imp in zip(FEATURE_NAMES, clf.feature_importances_)
        },
        "saved_to": str(output_path),
    }


if __name__ == "__main__":
    print(json.dumps(train_random_forest(), indent=2))
