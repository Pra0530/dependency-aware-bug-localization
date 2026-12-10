"""PyTorch Graph Neural Network (GCN message-passing) over NetworkX dependency graphs."""

from __future__ import annotations

import networkx as nx
import numpy as np
import torch
import torch.nn as nn


class GraphPropagationNet(nn.Module):
    """2-layer Graph Convolutional Network for propagating fault likelihood across modules."""

    def __init__(self, in_features: int = 3, hidden_dim: int = 16) -> None:
        super().__init__()
        self.lin1 = nn.Linear(in_features, hidden_dim)
        self.lin2 = nn.Linear(hidden_dim, 1)
        self.act = nn.ReLU()

        # Initialize near-identity propagation so untrained GNN still behaves sensibly
        with torch.no_grad():
            nn.init.xavier_uniform_(self.lin1.weight)
            nn.init.zeros_(self.lin1.bias)
            nn.init.xavier_uniform_(self.lin2.weight)
            nn.init.zeros_(self.lin2.bias)

    def forward(self, x: torch.Tensor, norm_adj: torch.Tensor) -> torch.Tensor:
        """Run 2-hop message passing: H1 = ReLU(A_hat @ X W1), out = sigmoid(A_hat @ H1 W2)."""
        h = self.act(self.lin1(norm_adj @ x))
        out = torch.sigmoid(self.lin2(norm_adj @ h)).squeeze(-1)
        return out


class GraphOnlyRanker:
    """Computes dependency-graph propagation scores using NetworkX + PyTorch GCN."""

    def __init__(self, damping: float = 0.65) -> None:
        self.damping = damping
        self.net = GraphPropagationNet(in_features=3, hidden_dim=16)
        self.net.eval()

    @staticmethod
    def build_normalized_adjacency(graph: nx.DiGraph, nodes: list[str]) -> torch.Tensor:
        """Build symmetrically normalized adjacency matrix A_hat = D^-0.5 (A + I) D^-0.5."""
        n = len(nodes)
        if n == 0:
            return torch.zeros((0, 0), dtype=torch.float32)

        idx = {node: i for i, node in enumerate(nodes)}
        adj = np.eye(n, dtype=np.float32)
        for u, v, data in graph.edges(data=True):
            if u in idx and v in idx:
                w = float(data.get("weight", 1.0))
                # Propagate both downstream (caller -> callee) and upstream (callee -> caller)
                adj[idx[u], idx[v]] = max(adj[idx[u], idx[v]], w)
                adj[idx[v], idx[u]] = max(adj[idx[v], idx[u]], w * 0.8)

        deg = adj.sum(axis=1)
        deg_inv_sqrt = np.power(np.maximum(deg, 1e-6), -0.5)
        d_mat = np.diag(deg_inv_sqrt)
        norm_adj = d_mat @ adj @ d_mat
        return torch.from_numpy(norm_adj.astype(np.float32))

    @torch.no_grad()
    def propagate(
        self,
        graph: nx.DiGraph,
        nodes: list[str],
        seed_scores: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Propagate structural + seed scores through the dependency graph."""
        if not nodes:
            return {}

        norm_adj = self.build_normalized_adjacency(graph, nodes)
        try:
            pr = nx.pagerank(graph, weight="weight") if graph.number_of_edges() > 0 else {}
        except Exception:
            pr = {}
        max_pr = max(pr.values(), default=1.0) or 1.0

        in_deg = dict(graph.in_degree())
        out_deg = dict(graph.out_degree())
        max_deg = max(list(in_deg.values()) + list(out_deg.values()) + [1])

        feats = np.zeros((len(nodes), 3), dtype=np.float32)
        seed_vec = np.zeros(len(nodes), dtype=np.float32)
        for i, node in enumerate(nodes):
            s = float(seed_scores.get(node, 0.0)) if seed_scores else 0.0
            seed_vec[i] = s
            feats[i, 0] = s
            feats[i, 1] = float(pr.get(node, 0.0)) / max_pr
            feats[i, 2] = float(in_deg.get(node, 0) + out_deg.get(node, 0)) / (2.0 * max_deg)

        x = torch.from_numpy(feats)
        gnn_out = self.net(x, norm_adj).numpy()
        # Combine 1-hop/2-hop diffused seed signal with learned GCN structural score
        diffused_seed = (norm_adj @ torch.from_numpy(seed_vec)).numpy()
        combined = self.damping * diffused_seed + (1.0 - self.damping) * gnn_out

        max_c = float(np.max(combined)) if len(combined) else 1.0
        if max_c > 0:
            combined = combined / max_c
        return {node: round(float(combined[i]), 6) for i, node in enumerate(nodes)}
