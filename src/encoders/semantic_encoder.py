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


DEFAULT_MODEL_NAME = "microsoft/unixcoder-base"
BASE_UNIXCODER_DIR = Path("models/base_unixcoder")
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
        max_length: int = 512,
    ) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        if model_name_or_path is None:
            if (FINETUNED_DIR / "config.json").exists():
                model_name_or_path = str(FINETUNED_DIR)
            elif (BASE_UNIXCODER_DIR / "config.json").exists():
                model_name_or_path = str(BASE_UNIXCODER_DIR)
            elif (BASE_LOCAL_DIR / "config.json").exists():
                model_name_or_path = str(BASE_LOCAL_DIR)
            else:
                model_name_or_path = DEFAULT_MODEL_NAME
        self.model_name = str(model_name_or_path)
        self.max_length = max_length
        self.device = _select_device()
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name, attn_implementation="eager").to(self.device)
        self.model.eval()
        self._doc_cache: dict[int, np.ndarray] = {}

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
        cache_key = hash(tuple(documents))
        if cache_key not in self._doc_cache:
            self._doc_cache[cache_key] = self.encode(documents)  # (N, D)
        d_vecs = self._doc_cache[cache_key]
        sims = (d_vecs @ q_vec.T).flatten()
        # Map cosine [-1, 1] -> [0, 1]
        return np.clip((sims + 1.0) / 2.0, 0.0, 1.0).astype(np.float32)

    def fine_tune_contrastive(
        self,
        pairs: Sequence[tuple[str, str]] | Sequence[tuple[str, str, str]],
        epochs: int = 4,
        batch_size: int = 8,
        lr: float = 2e-5,
        temperature: float = 0.07,
        save_dir: Path = FINETUNED_DIR,
    ) -> dict[str, list[float]]:
        """Fine-tune the Transformer bi-encoder using InfoNCE loss with optional same-repo hard negatives."""
        if not pairs:
            raise ValueError("Training pairs cannot be empty.")

        self.model.train()
        # Freeze embeddings and lower layers on 12-layer backbones (e.g. UniXcoder) for fast, stable fine-tuning
        num_layers = getattr(getattr(self.model, "config", None), "num_hidden_layers", 0)
        if num_layers >= 12:
            for name, param in self.model.named_parameters():
                if "embeddings." in name or any(f"encoder.layer.{i}." in name for i in range(num_layers - 4)):
                    param.requires_grad = False

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
        history: dict[str, list[float]] = {"epoch_loss": []}

        rng = np.random.default_rng(42)
        indices = np.arange(len(pairs))
        has_hard_neg = len(pairs[0]) == 3

        for _epoch in range(epochs):
            rng.shuffle(indices)
            total_loss = 0.0
            steps = 0
            for start in range(0, len(indices), batch_size):
                batch_idx = indices[start : start + batch_size]
                if len(batch_idx) < 2:
                    continue
                queries = [pairs[i][0] for i in batch_idx]
                pos_docs = [pairs[i][1] for i in batch_idx]

                q_enc = self.tokenizer(
                    queries, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                ).to(self.device)
                p_enc = self.tokenizer(
                    pos_docs, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                ).to(self.device)

                q_vec = self._mean_pool(self.model(**q_enc).last_hidden_state, q_enc["attention_mask"])
                p_vec = self._mean_pool(self.model(**p_enc).last_hidden_state, p_enc["attention_mask"])

                if has_hard_neg:
                    neg_docs = [pairs[i][2] for i in batch_idx]  # type: ignore[misc]
                    n_enc = self.tokenizer(
                        neg_docs, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                    ).to(self.device)
                    n_vec = self._mean_pool(self.model(**n_enc).last_hidden_state, n_enc["attention_mask"])
                    # Concatenate positives + hard negatives so each query contrasts against in-batch + hard neg
                    all_docs = torch.cat([p_vec, n_vec], dim=0)
                    logits = (q_vec @ all_docs.T) / temperature
                else:
                    logits = (q_vec @ p_vec.T) / temperature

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
            print(f"Epoch {_epoch + 1}/{epochs} - loss: {avg_loss:.5f}", flush=True)

        self.model.eval()
        save_dir.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(save_dir)
        self.tokenizer.save_pretrained(save_dir)
        self.model_name = str(save_dir)
        return history
