"""Answer generation with enforced citations.

Citation enforcement happens in four places:
  1. Relevance gate: if the best re-ranked chunk scores below `min_relevance_score`,
     the system refuses without calling the LLM, because there is no evidence to cite.
  2. Prompt: the model must cite a passage number after every sentence, or reply
     with the fixed refusal message.
  3. Post-check: citations are parsed and checked against the passages that were
     actually provided. An answer with no valid citation is replaced by a refusal.
  4. Claim verification: an NLI model checks every sentence against the passages it
     cites; unsupported sentences are removed, and if none remain the system refuses.

Run:  python -m src.generation "your question"
"""
import re
import sys

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from src.config import prompts, settings
from src.retrieval import get_retriever
from src.verification import verify_sentences

CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def format_context(chunks: list[dict]) -> str:
    return "\n\n".join(f"[{n}] {c['text']}" for n, c in enumerate(chunks, 1))


def split_sentences(answer: str) -> list[tuple[str, list[int]]]:
    """Split an answer into sentences, each with the passage numbers it cites.

    Handles both "claim [1]." and "claim. [1]" styles.
    """
    # Move citations that follow the full stop back before it: "claim. [1]" -> "claim [1]."
    text = re.sub(r"([.!?])\s*((?:\[\d+(?:\s*,\s*\d+)*\]\s*)+)", r" \2\1 ", answer.strip())
    sentences = []
    # Split only before a capital/digit, so abbreviations like "i.i.d. vectors" stay whole.
    for raw in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text):
        raw = raw.strip()
        if not raw:
            continue
        nums = [int(n) for group in CITATION.findall(raw) for n in group.split(",")]
        claim = re.sub(r"\s+", " ", CITATION.sub("", raw)).strip()
        claim = re.sub(r"\s+([.!?,;:])", r"\1", claim)
        if claim and claim not in ".!?":
            sentences.append((claim, nums))
    return sentences


def render(sentences: list[tuple[str, list[int]]]) -> str:
    """Rebuild answer text from (sentence, cites): "Claim [1][2]." """
    parts = []
    for text, nums in sentences:
        end = text[-1] if text[-1] in ".!?" else "."
        body = text[:-1] if text[-1] in ".!?" else text
        parts.append(f"{body} {''.join(f'[{n}]' for n in nums)}{end}")
    return " ".join(parts)


def is_refusal(answer: str) -> bool:
    return "does not contain sufficient information" in answer.lower()


def _refusal(question, chunks, reason, raw=None):
    return {
        "question": question, "answer": prompts()["refusal_message"], "raw_answer": raw,
        "refused": True, "refusal_reason": reason, "sentences": [], "citations": [],
        "invalid_citations": [], "chunks": chunks, "prompt_version": prompts()["version"],
    }


def generate_answer(question: str, chunks: list[dict] | None = None) -> dict:
    gen_cfg = settings()["generation"]
    if chunks is None:
        chunks = get_retriever().retrieve(question)

    # 1. Relevance gate
    best = max((c["score"] for c in chunks if c["score"] is not None), default=None)
    if not chunks or (best is not None and best < gen_cfg["min_relevance_score"]):
        return _refusal(question, chunks, "low_relevance")

    # 2. Prompted generation
    p = prompts()
    system = p["rag_system_prompt"].format(refusal_message=p["refusal_message"])
    user = p["rag_user_prompt"].format(context=format_context(chunks), query=question)
    llm = ChatOllama(model=gen_cfg["llm"], temperature=gen_cfg["temperature"], num_predict=300,
                     num_ctx=gen_cfg["context_window"])
    raw = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)]).content.strip()

    if is_refusal(raw):
        return _refusal(question, chunks, "model_declined", raw)

    # 3. Post-check citations
    sentences = split_sentences(raw)
    cited = sorted({n for _, nums in sentences for n in nums})
    valid = [n for n in cited if 1 <= n <= len(chunks)]
    invalid = [n for n in cited if n not in valid]
    if not valid:
        return _refusal(question, chunks, "no_valid_citations", raw)

    # 4. Claim verification: drop sentences the cited passages do not entail
    verification = None
    if settings()["verification"]["enabled"]:
        verification = verify_sentences(sentences, chunks)
        sentences = [(v["text"], v["cites"]) for v in verification if v["supported"]]
        if not sentences:
            result = _refusal(question, chunks, "unsupported_claims", raw)
            result["verification"] = verification
            return result
        valid = sorted({n for _, nums in sentences for n in nums if 1 <= n <= len(chunks)})

    answer = render(sentences)
    return {
        "question": question,
        "answer": answer,
        "raw_answer": raw,
        "refused": False,
        "refusal_reason": None,
        "verification": verification,
        "sentences": [{"text": s, "cites": nums} for s, nums in sentences],
        "citations": [
            {"n": n, "chunk_id": chunks[n - 1]["chunk_id"], "title": chunks[n - 1]["title"],
             "section": chunks[n - 1]["section"], "url": chunks[n - 1]["url"]}
            for n in valid
        ],
        "invalid_citations": invalid,
        "chunks": chunks,
        "prompt_version": p["version"],
    }


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What do the k1 and b parameters control in BM25?"
    result = generate_answer(q)
    print(f"Q: {q}\n\n{result['answer']}\n")
    if result["refused"]:
        print(f"(refused: {result['refusal_reason']})")
    for c in result["citations"]:
        print(f"[{c['n']}] {c['title']} > {c['section']}  ({c['chunk_id']})  {c['url']}")
    if result["invalid_citations"]:
        print(f"Invalid citations dropped: {result['invalid_citations']}")
