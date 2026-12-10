"""Fine-tuning pipeline for the Transformer semantic bug-to-code encoder."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.encoders.semantic_encoder import BASE_LOCAL_DIR, FINETUNED_DIR, TransformerSemanticEncoder


EVAL_REPOS = {"psf/requests", "pallets/flask", "pytest-dev/pytest"}
DATA_PATH = Path("data/swebench_lite_clean.json")


def extract_buggy_code_context(patch: str, max_chars: int = 1200) -> str:
    """Extract file paths and pre-fix context/removed lines from a unified diff."""
    lines: list[str] = []
    for raw in patch.splitlines():
        if raw.startswith("--- a/"):
            lines.append(f"FILE: {raw[6:]}")
        elif raw.startswith("@@"):
            # Function/class header context after @@ ... @@
            parts = raw.split("@@")
            if len(parts) >= 3 and parts[2].strip():
                lines.append(parts[2].strip())
        elif raw.startswith("-") and not raw.startswith("---"):
            lines.append(raw[1:])
        elif raw.startswith(" "):
            lines.append(raw[1:])
    text = re.sub(r"\s+", " ", "\n".join(lines)).strip()
    return text[:max_chars]


def build_training_pairs(
    dataset_path: Path = DATA_PATH,
    held_out_repos: set[str] = EVAL_REPOS,
) -> list[tuple[str, str]]:
    """Build (bug_report, buggy_code_context) pairs excluding held-out evaluation repos."""
    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    pairs: list[tuple[str, str]] = []
    for rec in records:
        if rec["repo"] in held_out_repos:
            continue
        query = rec["problem_statement"][:1000]
        code_ctx = extract_buggy_code_context(rec.get("patch", ""))
        if not code_ctx:
            code_ctx = " ".join(rec.get("ground_truth_files", []))
        if query and code_ctx:
            pairs.append((query, code_ctx))
    return pairs


def run_fine_tuning(epochs: int = 4, batch_size: int = 16, lr: float = 2e-5) -> dict:
    """Fine-tune the Transformer bi-encoder and save checkpoint to models/finetuned_semantic."""
    pairs = build_training_pairs()
    base_model = str(BASE_LOCAL_DIR) if (BASE_LOCAL_DIR / "config.json").exists() else "sentence-transformers/all-MiniLM-L6-v2"
    encoder = TransformerSemanticEncoder(model_name_or_path=base_model)
    history = encoder.fine_tune_contrastive(
        pairs=pairs,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        save_dir=FINETUNED_DIR,
    )
    return {
        "num_training_pairs": len(pairs),
        "epochs": epochs,
        "loss_history": history["epoch_loss"],
        "saved_to": str(FINETUNED_DIR),
    }


if __name__ == "__main__":
    result = run_fine_tuning()
    print(json.dumps(result, indent=2))
