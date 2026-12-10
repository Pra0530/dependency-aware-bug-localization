"""IR (TF-IDF) and Transformer-based semantic encoders with PyTorch contrastive fine-tuning."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import AutoModel, AutoTokenizer


DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BASE_LOCAL_DIR = Path("models/base_minilm")
FINETUNED_DIR = Path("models/finetuned_semantic")


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class TFIDFEncoder:
    """Lexical / keyword-only IR baseline using TF-IDF cosine similarity."""

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            token_pattern=r"[A-Za-z_][A-Za-z0-9_]{1,}",
            ngram_range=(1, 2),
            max_features=20000,
        )

    def score_documents(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Return cosine similarity scores in [0, 1] between query and each document."""
        if not documents:
            return np.array([], dtype=np.float32)
        corpus = list(documents) + [query]
        tfidf = self.vectorizer.fit_transform(corpus)
        doc_vecs = tfidf[:-1]
        query_vec = tfidf[-1]
        sims = cosine_similarity(query_vec, doc_vecs).flatten()
        return np.clip(sims, 0.0, 1.0).astype(np.float32)


class TransformerSemanticEncoder:
    """PyTorch + Transformers bi-encoder for bug-report to source-code semantic matching."""

    def __init__(
        self,
        model_name_or_path: str | Path | None = None,
        max_length: int = 256,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        if model_name_or_path is None:
            if (FINETUNED_DIR / "config.json").exists():
                model_name_or_path = str(FINETUNED_DIR)
            elif (BASE_LOCAL_DIR / "config.json").exists():
                model_name_or_path = str(BASE_LOCAL_DIR)
            else:
                model_name_or_path = DEFAULT_MODEL_NAME
        self.model_name = str(model_name_or_path)
        self.max_length = max_length
        self.device = _select_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        summed = torch.sum(last_hidden_state * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return F.normalize(summed / counts, p=2, dim=1)

    @torch.no_grad()
    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        """Encode a list of strings into L2-normalized numpy embeddings."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        self.model.eval()
        all_vecs: list[np.ndarray] = []
        for i in range(0, len(texts), batch_size):
            batch = list(texts[i : i + batch_size])
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            out = self.model(**enc)
            vecs = self._mean_pool(out.last_hidden_state, enc["attention_mask"])
            all_vecs.append(vecs.cpu().numpy())
        return np.vstack(all_vecs).astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """Encode a single text string."""
        return self.encode([text])[0]

    def score_documents(self, query: str, documents: Sequence[str]) -> np.ndarray:
        """Return normalized [0, 1] semantic similarity between query and documents."""
        if not documents:
            return np.array([], dtype=np.float32)
        q_vec = self.encode([query])  # (1, D)
        d_vecs = self.encode(documents)  # (N, D)
        sims = (d_vecs @ q_vec.T).flatten()
        # Map cosine [-1, 1] -> [0, 1]
        return np.clip((sims + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)

    def fine_tune_contrastive(
        self,
        pairs: Sequence[tuple[str, str]],
        epochs: int = 3,
        batch_size: int = 8,
        lr: float = 2e-5,
        temperature: float = 0.07,
        save_dir: Path = FINETUNED_DIR,
    ) -> dict[str, list[float]]:
        """Fine-tune the Transformer bi-encoder using InfoNCE contrastive loss on (bug, code) pairs."""
        if not pairs:
            raise ValueError("Training pairs cannot be empty.")

        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        history: dict[str, list[float]] = {"epoch_loss": []}

        rng = np.random.default_rng(42)
        indices = np.arange(len(pairs))

        for _epoch in range(epochs):
            rng.shuffle(indices)
            total_loss = 0.0
            steps = 0
            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                if len(batch_idx) < 2:
                    continue
                queries = [pairs[i][0] for i in batch_idx]
                docs = [pairs[i][1] for i in batch_idx]

                q_enc = self.tokenizer(
                    queries, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                ).to(self.device)
                d_enc = self.tokenizer(
                    docs, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                ).to(self.device)

                q_vec = self._mean_pool(self.model(**q_enc).last_hidden_state, q_enc["attention_mask"])
                d_vec = self._mean_pool(self.model(**d_enc).last_hidden_state, d_enc["attention_mask"])

                logits = (q_vec @ d_vec.T) / temperature
                labels = torch.arange(len(batch_idx), device=self.device)
                loss = F.cross_entropy(logits, labels)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

                total_loss += float(loss.item())
                steps += 1

            avg_loss = total_loss / max(steps, 1)
            history["epoch_loss"].append(round(avg_loss, 5))

        self.model.eval()
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        self.model_name = str(save_dir)
        return history
