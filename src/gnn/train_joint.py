"""Joint end-to-end training of GraphPropagationNet and (alpha_sem, beta_dep, gamma_hist) fusion weights."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.encoders.semantic_encoder import TFIDFEncoder, TransformerSemanticEncoder
from src.evaluation.benchmark import ensure_repo_cloned
from src.gnn.graph_ranker import JOINT_CKPT_PATH, GraphOnlyRanker, JointHybridRanker
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files


DATA_PATH = Path("data/swebench_lite_clean.json")
TRAIN_REPOS = ["mwaskom/seaborn"]


def train_joint_ranker(epochs: int = 20, lr: float = 1e-2) -> dict:
    """Train GraphPropagationNet + fusion logits jointly with MarginRankingLoss."""
    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    train_records = [r for r in records if r["repo"] in TRAIN_REPOS]

    encoder = TransformerSemanticEncoder()
    lexical = TFIDFEncoder()
    model = JointHybridRanker(in_features=3, hidden_dim=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MarginRankingLoss(margin=0.2)

    repo_bundles: list[tuple[list[str], torch.Tensor, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int], list[int]]]]] = []
    rng = random.Random(42)

    for repo_slug in TRAIN_REPOS:
        repo_dir = ensure_repo_cloned(repo_slug)
        files = load_python_files(repo_dir)
        dg = DependencyGraph()
        dg.build_from_ast(files)
        hist = extract_git_history_risk(repo_dir, list(files.keys()), max_commits=100)

        all_paths = sorted(files.keys())
        norm_adj = GraphOnlyRanker.build_normalized_adjacency(dg.graph, all_paths)
        docs = [f"{fp}\n{files[fp][:2500]}" for fp in all_paths]
        hist_vec = torch.tensor([float(hist.get(fp, 0.0)) for fp in all_paths], dtype=torch.float32)

        examples = []
        for rec in train_records:
            if rec["repo"] != repo_slug:
                continue
            gt_set = {f for f in rec["ground_truth_files"] if f in files}
            if not gt_set:
                continue
            bug = BugReport(bug_id=rec["instance_id"], title_desc=rec["problem_statement"][:1500])
            dense = encoder.score_documents(bug.full_text(), docs)
            lex = lexical.score_documents(bug.full_text(), docs)
            if float(np.ptp(dense)) > 1e-6:
                dense = (dense - float(np.min(dense))) / float(np.ptp(dense))
            if float(np.ptp(lex)) > 1e-6:
                lex = (lex - float(np.min(lex))) / float(np.ptp(lex))
            sem = 0.60 * dense + 0.40 * lex
            sem_map = {fp: float(sem[i]) for i, fp in enumerate(all_paths)}

            x, sem_vec = GraphOnlyRanker.build_node_features(dg.graph, all_paths, sem_map)
            pos_idx = [i for i, fp in enumerate(all_paths) if fp in gt_set]
            neg_idx = [i for i, fp in enumerate(all_paths) if fp not in gt_set and "test" not in fp.lower()]
            if pos_idx and neg_idx:
                examples.append((x, sem_vec, hist_vec, pos_idx, neg_idx))

        if examples:
            repo_bundles.append((all_paths, norm_adj, examples))

    loss_history: list[float] = []
    model.train()
    for _epoch in range(epochs):
        total_loss = 0.0
        steps = 0
        for _paths, norm_adj, examples in repo_bundles:
            for x, sem_vec, hist_vec, pos_idx, neg_idx in examples:
                scores = model(x, norm_adj, sem_vec, hist_vec)
                pos_scores = []
                neg_scores = []
                for p in pos_idx:
                    sampled_negs = rng.sample(neg_idx, k=min(10, len(neg_idx)))
                    for n in sampled_negs:
                        pos_scores.append(scores[p])
                        neg_scores.append(scores[n])
                if not pos_scores:
                    continue
                pos_t = torch.stack(pos_scores)
                neg_t = torch.stack(neg_scores)
                target = torch.ones_like(pos_t)
                loss = criterion(pos_t, neg_t, target)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item())
                steps += 1
        loss_history.append(round(total_loss / max(steps, 1), 5))

    model.eval()
    JOINT_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fw = model.fusion_weights()
    torch.save({"gnn": model.gnn.state_dict(), "fusion_weights": fw}, JOINT_CKPT_PATH)
    return {
        "epochs": epochs,
        "loss_history": loss_history,
        "learned_fusion_weights": {"alpha_sem": round(fw[0], 4), "beta_dep": round(fw[1], 4), "gamma_hist": round(fw[2], 4)},
        "saved_to": str(JOINT_CKPT_PATH),
    }


if __name__ == "__main__":
    print(json.dumps(train_joint_ranker(), indent=2))
