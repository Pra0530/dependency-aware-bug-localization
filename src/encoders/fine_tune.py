"""Fine-tuning pipeline for the UniXcoder code-pretrained semantic encoder with hard negatives."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

from src.encoders.semantic_encoder import (
    BASE_LOCAL_DIR,
    BASE_UNIXCODER_DIR,
    DEFAULT_MODEL_NAME,
    FINETUNED_DIR,
    TransformerSemanticEncoder,
)


EVAL_REPOS = {"psf/requests", "pallets/flask", "pytest-dev/pytest"}
DATA_PATH = Path("data/swebench_lite_clean.json")


def extract_buggy_code_context(patch: str, max_chars: int = 2000) -> str:
    """Extract file paths, method headers (@@ ... @@), and pre-fix code lines from a diff."""
    lines: list[str] = []
    for raw in patch.splitlines():
        if raw.startswith("--- a/"):
            lines.append(f"FILE: {raw[6:]}")
        elif raw.startswith("@@"):
            parts = raw.split("@@")
            if len(parts) >= 3 and parts[2].strip():
                lines.append(f"DEF: {parts[2].strip()}")
        elif raw.startswith("-") and not raw.startswith("---"):
            lines.append(raw[1:])
        elif raw.startswith(" "):
            lines.append(raw[1:])
    text = re.sub(r"\s+", " ", "\n".join(lines)).strip()
    return text[:max_chars]


def build_training_triplets(
    dataset_path: Path = DATA_PATH,
    held_out_repos: set[str] = EVAL_REPOS,
    seed: int = 42,
) -> list[tuple[str, str, str]]:
    """Build (bug_report, positive_code, same_repo_hard_negative) triplets."""
    records = json.loads(dataset_path.read_text(encoding="utf-8"))
    by_repo: dict[str, list[tuple[str, str, str]]] = {}

    for rec in records:
        repo = rec["repo"]
        if repo in held_out_repos:
            continue
        query = rec["problem_statement"][:1500]
        code_ctx = extract_buggy_code_context(rec.get("patch", ""))
        if not code_ctx:
            code_ctx = " ".join(rec.get("ground_truth_files", []))
        if query and code_ctx:
            by_repo.setdefault(repo, []).append((rec["instance_id"], query, code_ctx))

    rng = random.Random(seed)
    all_contexts = [item[2] for items in by_repo.values() for item in items]
    triplets: list[tuple[str, str, str]] = []

    for _repo, items in by_repo.items():
        for iid, query, pos_ctx in items:
            same_repo_others = [c for other_id, _, c in items if other_id != iid]
            if same_repo_others:
                hard_neg = rng.choice(same_repo_others)
            else:
                hard_neg = rng.choice(all_contexts)
            triplets.append((query, pos_ctx, hard_neg))
    return triplets


def run_fine_tuning(epochs: int = 3, batch_size: int = 4, lr: float = 2e-5) -> dict:
    """Fine-tune the code-pretrained Transformer bi-encoder with hard-negative mining."""
    triplets = build_training_triplets()
    if (BASE_UNIXCODER_DIR / "config.json").exists():
        base_model = str(BASE_UNIXCODER_DIR)
    elif (BASE_LOCAL_DIR / "config.json").exists():
        base_model = str(BASE_LOCAL_DIR)
    else:
        base_model = DEFAULT_MODEL_NAME

    encoder = TransformerSemanticEncoder(model_name_or_path=base_model, max_length=384)
    history = encoder.fine_tune_contrastive(
        pairs=triplets,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        save_dir=FINETUNED_DIR,
    )
    return {
        "base_model": base_model,
        "num_training_triplets": len(triplets),
        "epochs": epochs,
        "loss_history": history["epoch_loss"],
        "saved_to": str(FINETUNED_DIR),
    }


if __name__ == "__main__":
    result = run_fine_tuning()
    print(json.dumps(result, indent=2))
