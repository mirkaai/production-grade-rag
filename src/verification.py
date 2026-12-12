"""Claim verification with a natural-language-inference (NLI) cross-encoder.

Each answer sentence is checked against the passages it cites. NLI models are
trained on short premises and score near zero when given a whole 500-token passage,
so each passage is split into windows of 1, 2 and 3 consecutive sentences and the
best entailment probability is kept (the SummaC approach).

Used in two places:
  - generation: sentences that are not entailed are removed before the answer is shown
  - evaluation: the share of entailed sentences in the raw LLM output is the
    faithfulness score
"""
import re
from functools import lru_cache

from src.config import settings
from src.models import device

WINDOW_SIZES = (1, 2, 3)


@lru_cache
def _nli():
    from sentence_transformers import CrossEncoder
    cfg = settings()["verification"]
    model = CrossEncoder(cfg["nli_model"], revision=cfg["nli_model_revision"], device=device())
    labels = {v.lower(): int(k) for k, v in model.config.id2label.items()}
    return model, labels["entailment"]


def premise_windows(chunk_text: str) -> list[str]:
    body = chunk_text.split("\n", 1)[-1]  # drop the "Title > Section" header
    sents = [s for s in re.split(r"(?<=[.!?])\s+|\n+", body) if s.strip()]
    windows = []
    for size in WINDOW_SIZES:
        windows += [" ".join(sents[i:i + size]) for i in range(max(1, len(sents) - size + 1))]
    return windows


def verify_sentences(sentences: list[tuple[str, list[int]]], chunks: list[dict]) -> list[dict]:
    """Return one dict per sentence with its best entailment score and `supported` flag."""
    threshold = settings()["verification"]["entailment_threshold"]
    model, idx = _nli()
    judged = []
    for text, cites in sentences:
        pairs = [(w, text) for n in cites if 1 <= n <= len(chunks)
                 for w in premise_windows(chunks[n - 1]["text"])]
        best = float(model.predict(pairs, apply_softmax=True, batch_size=64)[:, idx].max()) if pairs else 0.0
        judged.append({"text": text, "cites": cites, "entailment": round(best, 3),
                       "supported": best >= threshold})
    return judged
