"""Lazily loaded models, shared by ingestion, retrieval and evaluation."""
from functools import lru_cache

import torch

from src.config import settings


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache
def tokenizer():
    from transformers import AutoTokenizer
    cfg = settings()["ingestion"]
    return AutoTokenizer.from_pretrained(cfg["embedding_model"], revision=cfg["embedding_model_revision"])


@lru_cache
def embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings
    cfg = settings()["ingestion"]
    return HuggingFaceEmbeddings(
        model_name=cfg["embedding_model"],
        model_kwargs={"device": device(), "revision": cfg["embedding_model_revision"]},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder
    cfg = settings()["retrieval"]
    return CrossEncoder(cfg["reranker_model"], revision=cfg["reranker_model_revision"], device=device())
