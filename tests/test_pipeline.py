import json
import re

from src.config import ROOT, path, prompts, settings
from src.generation import is_refusal, split_sentences
from src.ingestion import split_sections
from src.retrieval import reciprocal_rank_fusion, tokenize


# ---------------------------------------------------------------- citations
def test_citation_after_sentence():
    assert split_sentences("BM25 is a ranking function [1]. It has two parameters [2][3].") == [
        ("BM25 is a ranking function.", [1]),
        ("It has two parameters.", [2, 3]),
    ]


def test_citation_after_full_stop_is_attached_to_previous_sentence():
    assert split_sentences("BM25 is a ranking function. [1] It was built at City University. [2]") == [
        ("BM25 is a ranking function.", [1]),
        ("It was built at City University.", [2]),
    ]


def test_comma_separated_citations_and_uncited_sentence():
    assert split_sentences("Claim one [1, 3]. Claim two.") == [
        ("Claim one.", [1, 3]),
        ("Claim two.", []),
    ]


def test_math_brackets_are_not_citations():
    assert split_sentences("k1 is usually in [1.2,2.0] [1].") == [("k1 is usually in [1.2,2.0].", [1])]


def test_refusal_detection():
    assert is_refusal(prompts()["refusal_message"])
    assert not is_refusal("BM25 is a ranking function [1].")


# ---------------------------------------------------------------- retrieval
def test_rrf_rewards_items_ranked_well_by_both_retrievers():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert fused[0] == "b"
    assert set(fused) == {"a", "b", "c", "d"}


def test_tokenize_drops_stopwords_and_punctuation():
    assert tokenize("What is the BM25 k1 parameter?") == ["bm25", "k1", "parameter"]


# ---------------------------------------------------------------- ingestion
def test_split_sections_uses_level_two_headings_only():
    title, sections = split_sections("= Doc =\n\nIntro text.\n\n== A ==\nBody A.\n=== Sub ===\nMore A.\n== B ==\nBody B.")
    assert title == "Doc"
    assert [name for name, _ in sections] == ["Introduction", "A", "B"]
    assert "=== Sub ===" in sections[1][1]


# ---------------------------------------------------------------- golden dataset
def test_golden_dataset_is_well_formed_and_grounded():
    items = json.loads((ROOT / "eval" / "golden_dataset.json").read_text(encoding="utf-8"))
    corpus = path(settings()["corpus"]["dir"])
    norm = lambda s: re.sub(r"\s+", " ", s).lower()  # noqa: E731
    ids = [it["id"] for it in items]
    assert len(ids) == len(set(ids)), "duplicate ids"
    assert any(not it["answerable"] for it in items), "need unanswerable questions to test refusals"
    for it in items:
        if it["answerable"]:
            doc = (corpus / f"{it['source_doc']}.txt").read_text(encoding="utf-8")
            assert norm(it["evidence"]) in norm(doc), f"{it['id']}: evidence not found in {it['source_doc']}"
