"""Phase 2 retrieval: BM25 + vector search, fused with Reciprocal Rank Fusion, then
re-scored by a cross-encoder.

Modes (used by the evaluation to compare them):
  vector          dense semantic search only
  bm25            keyword search only
  hybrid          BM25 + vector, fused with RRF
  hybrid_rerank   hybrid, then cross-encoder re-ranking (default)

Run:  python -m src.retrieval "your question"
"""
import json
import re
import sys
from functools import lru_cache

from langchain_chroma import Chroma
from rank_bm25 import BM25Okapi

from src.config import path, settings
from src.models import embeddings, reranker

MODES = ("vector", "bm25", "hybrid", "hybrid_rerank")

STOPWORDS = set(
    "a an and are as at be by for from has have how in is it its of on or that the this "
    "to was were what when where which who why with does do did can".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[str]:
    """Merge several ranked lists of ids: each list adds 1 / (k + rank) to an id's score."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    def __init__(self):
        self.cfg = settings()["retrieval"]
        vs_cfg = settings()["vector_store"]
        with open(path(vs_cfg["chunks_file"]), encoding="utf-8") as f:
            self.chunks = [json.loads(line) for line in f]
        self.by_id = {c["chunk_id"]: c for c in self.chunks}
        self.ids = [c["chunk_id"] for c in self.chunks]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.vector_store = Chroma(
            collection_name=vs_cfg["collection"],
            persist_directory=str(path(vs_cfg["persist_dir"])),
            embedding_function=embeddings(),
        )

    def bm25_search(self, query: str, k: int) -> list[str]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.ids[i] for i in ranked[:k] if scores[i] > 0]

    def vector_search(self, query: str, k: int) -> list[str]:
        docs = self.vector_store.similarity_search(query, k=k)
        return [d.metadata["chunk_id"] for d in docs]

    def rerank(self, query: str, chunk_ids: list[str]) -> list[tuple[str, float]]:
        if not chunk_ids:
            return []
        scores = reranker().predict([(query, self.by_id[i]["text"]) for i in chunk_ids])
        return sorted(zip(chunk_ids, map(float, scores)), key=lambda x: x[1], reverse=True)

    def retrieve(self, query: str, mode: str = "hybrid_rerank", k: int | None = None) -> list[dict]:
        """Return the top-k chunks (dicts with text, ids and a `score`)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        k = k or self.cfg["final_k"]
        n = self.cfg["candidates_per_retriever"]

        if mode == "vector":
            ranked = [(i, None) for i in self.vector_search(query, k)]
        elif mode == "bm25":
            ranked = [(i, None) for i in self.bm25_search(query, k)]
        else:
            fused = reciprocal_rank_fusion(
                [self.bm25_search(query, n), self.vector_search(query, n)], k=self.cfg["rrf_k"]
            )
            if mode == "hybrid":
                ranked = [(i, None) for i in fused[:k]]
            else:
                ranked = self.rerank(query, fused[: self.cfg["rerank_candidates"]])[:k]

        return [{**self.by_id[i], "score": s} for i, s in ranked]


@lru_cache
def get_retriever() -> Retriever:
    return Retriever()


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What do the k1 and b parameters control in BM25?"
    print(f"Query: {question}\n")
    for rank, c in enumerate(get_retriever().retrieve(question), 1):
        score = f"{c['score']:.2f}" if c["score"] is not None else "-"
        print(f"{rank}. [{c['chunk_id']}] score={score}  ({c['title']} > {c['section']})")
        print("   " + c["text"].split("\n", 1)[1][:160].replace("\n", " ") + "...\n")
