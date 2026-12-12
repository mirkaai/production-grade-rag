"""Offline evaluation against the golden dataset.

Stage `retrieval` (no LLM, fast, deterministic):
  For each retrieval mode, does a chunk containing the question's evidence appear
  in the top 5? Reports hit rate@5 and MRR@5 (how high the first correct chunk ranks).

Stage `generation` (needs Ollama with the generator and the Ragas judge model):
  Runs the full pipeline and measures
  - faithfulness: share of the LLM's raw answer sentences that are entailed by the
    passages they cite, judged by an NLI cross-encoder (no LLM judge, so the score is
    reproducible). Measured before runtime verification removes unsupported sentences.
  - ragas faithfulness: the Ragas metric on the same raw answers. A judge LLM splits
    each answer into claims and checks every claim against the retrieved chunks.
    `ragas_judged` is the share of answers the judge returned a usable score for.
  - sentences removed: share of sentences that verification removed
  - citation validity: share of citations that point to a passage that was provided
  - correct source cited: answers that cite the chunk holding the evidence
  - answerable answered / unanswerable refused: does citation enforcement decline
    exactly when it should?

Usage:
  python -m eval.evaluate                       # both stages
  python -m eval.evaluate --stage retrieval --check
  python -m eval.evaluate --stage generation --limit 20
`--check` exits with status 1 if a metric is below configs/eval_thresholds.yaml (used by CI).
"""
import argparse
import asyncio
import json
import math
import re
import sys
import time
from datetime import datetime, timezone

from src.config import ROOT, prompts, settings, thresholds
from src.retrieval import MODES, get_retriever
from src.verification import verify_sentences

GOLDEN = ROOT / "eval" / "golden_dataset.json"
RESULTS_DIR = ROOT / "eval" / "results"
K = 5


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def contains_evidence(chunk: dict, item: dict) -> bool:
    return chunk["doc_id"] == item["source_doc"] and norm(item["evidence"]) in norm(chunk["text"])


def load_golden(limit: int | None) -> list[dict]:
    items = json.loads(GOLDEN.read_text(encoding="utf-8"))
    unverified = sum(not it["verified"] for it in items)
    if unverified:
        print(f"Note: {unverified}/{len(items)} golden items are not yet marked verified=true.\n")
    if limit:
        # keep the answerable/unanswerable mix when limiting
        ans = [it for it in items if it["answerable"]]
        una = [it for it in items if not it["answerable"]]
        n_una = max(1, round(limit * len(una) / len(items)))
        items = ans[: limit - n_una] + una[:n_una]
    return items


# ---------------------------------------------------------------- retrieval
def evaluate_retrieval(items: list[dict]) -> dict:
    retriever = get_retriever()
    answerable = [it for it in items if it["answerable"]]
    results = {}
    for mode in MODES:
        ranks, start = [], time.perf_counter()
        for it in answerable:
            chunks = retriever.retrieve(it["question"], mode=mode, k=K)
            rank = next((r for r, c in enumerate(chunks, 1) if contains_evidence(c, it)), None)
            ranks.append(rank)
        n = len(ranks)
        results[mode] = {
            "hit_rate_at_1": sum(r == 1 for r in ranks) / n,
            "hit_rate_at_5": sum(r is not None for r in ranks) / n,
            "mrr_at_5": sum(1 / r for r in ranks if r) / n,
            "avg_latency_ms": 1000 * (time.perf_counter() - start) / n,
            "misses": [it["id"] for it, r in zip(answerable, ranks) if r is None],
        }

    print(f"Retrieval ({len(answerable)} answerable questions, top {K})")
    print(f"{'mode':<15}{'hit@1':>8}{'hit@5':>8}{'MRR@5':>8}{'ms/query':>10}")
    for mode, r in results.items():
        print(f"{mode:<15}{r['hit_rate_at_1']:>8.2%}{r['hit_rate_at_5']:>8.2%}"
              f"{r['mrr_at_5']:>8.3f}{r['avg_latency_ms']:>10.0f}")
    print()
    return results


# ---------------------------------------------------------------- generation
def judged_sentences(result: dict) -> list[dict]:
    """NLI judgments of the raw LLM sentences (before verification removed any)."""
    if result.get("verification") is not None:
        return result["verification"]
    sentences = [(s["text"], s["cites"]) for s in result["sentences"]]
    return verify_sentences(sentences, result["chunks"]) if sentences else []


def ragas_faithfulness(cases: list[dict]) -> list[float]:
    """Ragas faithfulness per case (id, question, answer, contexts). NaN when the judge's
    output could not be parsed."""
    from instructor.core import InstructorError
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import Faithfulness

    cfg = settings()["ragas"]

    async def score_all() -> list[float]:
        scores = []
        async with AsyncOpenAI(base_url=cfg["base_url"], api_key="ollama") as client:
            metric = Faithfulness(llm=llm_factory(cfg["judge_llm"], client=client, temperature=0.0))
            for i, case in enumerate(cases, 1):
                try:
                    result = await metric.ascore(user_input=case["question"], response=case["answer"],
                                                 retrieved_contexts=case["contexts"])
                    score = result.value
                except InstructorError:
                    score = float("nan")
                scores.append(score)
                print(f"[{i:>3}/{len(cases)}] {case['id']} ragas={score:.2f}")
        return scores

    return asyncio.run(score_all())


def evaluate_generation(items: list[dict]) -> dict:
    from src.generation import generate_answer

    rows, ragas_cases = [], []
    for i, it in enumerate(items, 1):
        start = time.perf_counter()
        result = generate_answer(it["question"])
        latency = time.perf_counter() - start
        row = {"id": it["id"], "question": it["question"], "answerable": it["answerable"],
               "answer": result["answer"], "refused": result["refused"],
               "refusal_reason": result["refusal_reason"], "latency_sec": round(latency, 2)}
        judged = judged_sentences(result) if result["refusal_reason"] in (None, "unsupported_claims") else []
        if judged:
            row["faithfulness"] = sum(j["supported"] for j in judged) / len(judged)
            row["sentences_judged"] = judged
            ragas_cases.append({"id": it["id"], "question": it["question"],
                                "answer": " ".join(j["text"] for j in judged),
                                "contexts": [c["text"] for c in result["chunks"]]})
        if not result["refused"]:
            n_cites = sum(len(s["cites"]) for s in result["sentences"])
            n_invalid = sum(n not in range(1, len(result["chunks"]) + 1)
                            for s in result["sentences"] for n in s["cites"])
            row.update({
                "citations_total": n_cites,
                "citations_invalid": n_invalid,
                "citations": [c["chunk_id"] for c in result["citations"]],
            })
            if it["answerable"]:
                row["correct_source_cited"] = any(
                    contains_evidence(result["chunks"][c["n"] - 1], it) for c in result["citations"])
        rows.append(row)
        faith = f"faith={row['faithfulness']:.2f}" if "faithfulness" in row else ""
        status = f"refused:{row['refusal_reason']}" if row["refused"] else "answered"
        status = f"{status} {faith}"
        print(f"[{i:>3}/{len(items)}] {it['id']} {status:<32} {it['question'][:50]}")

    if ragas_cases:
        print(f"\nRagas faithfulness, judge: {settings()['ragas']['judge_llm']}")
        by_id = {r["id"]: r for r in rows}
        for case, score in zip(ragas_cases, ragas_faithfulness(ragas_cases)):
            if not math.isnan(score):
                by_id[case["id"]]["ragas_faithfulness"] = score

    answered = [r for r in rows if not r["refused"]]
    ans_rows = [r for r in rows if r["answerable"]]
    una_rows = [r for r in rows if not r["answerable"]]
    cites = sum(r["citations_total"] for r in answered)
    answered_ans = [r for r in answered if r["answerable"]]

    judged_rows = [r for r in rows if "faithfulness" in r]
    all_judged = [j for r in judged_rows for j in r["sentences_judged"]]
    ragas_rows = [r for r in rows if "ragas_faithfulness" in r]
    metrics = {
        # faithfulness of the raw LLM output, before verification removed anything
        "faithfulness": sum(r["faithfulness"] for r in judged_rows) / len(judged_rows) if judged_rows else 0.0,
        "ragas_faithfulness": (sum(r["ragas_faithfulness"] for r in ragas_rows) / len(ragas_rows)
                               if ragas_rows else 0.0),
        "ragas_judged": len(ragas_rows) / len(judged_rows) if judged_rows else 0.0,
        "sentences_removed": (sum(not j["supported"] for j in all_judged) / len(all_judged)
                              if all_judged and settings()["verification"]["enabled"] else 0.0),
        "citation_validity": 1 - sum(r["citations_invalid"] for r in answered) / cites if cites else 0.0,
        "correct_source_cited": (sum(r["correct_source_cited"] for r in answered_ans) / len(answered_ans)
                                 if answered_ans else 0.0),
        "answerable_answered": sum(not r["refused"] for r in ans_rows) / len(ans_rows) if ans_rows else 0.0,
        "unanswerable_refused": sum(r["refused"] for r in una_rows) / len(una_rows) if una_rows else 0.0,
        "avg_latency_sec": sum(r["latency_sec"] for r in rows) / len(rows),
    }
    print(f"\nGeneration (mode: hybrid_rerank, prompt v{prompts()['version']}, "
          f"verification {'on' if settings()['verification']['enabled'] else 'off'})")
    for name, value in metrics.items():
        print(f"  {name:<22}{value:.2f}" if name == "avg_latency_sec" else f"  {name:<22}{value:.2%}")
    print()
    return {"metrics": metrics, "rows": rows}


# ---------------------------------------------------------------- gate
def check(report: dict) -> list[str]:
    failures = []
    gates = thresholds()
    if "retrieval" in report:
        r = report["retrieval"]["hybrid_rerank"]
        for name, minimum in gates["retrieval"].items():
            if r[name] < minimum:
                failures.append(f"retrieval.{name} = {r[name]:.3f} < {minimum}")
    if "generation" in report:
        g = report["generation"]["metrics"]
        for name, minimum in gates["generation"].items():
            if g[name] < minimum:
                failures.append(f"generation.{name} = {g[name]:.3f} < {minimum}")
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["retrieval", "generation", "all"], default="all")
    parser.add_argument("--limit", type=int, help="evaluate only the first N golden items")
    parser.add_argument("--check", action="store_true", help="fail if below thresholds")
    args = parser.parse_args()

    items = load_golden(args.limit)
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_version": prompts()["version"],
        "settings": settings(),
        "n_items": len(items),
    }
    if args.stage in ("retrieval", "all"):
        report["retrieval"] = evaluate_retrieval(items)
    if args.stage in ("generation", "all"):
        report["generation"] = evaluate_generation(items)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{report['timestamp'].replace(':', '-')}_{args.stage}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Full report: {out.relative_to(ROOT)}")

    if args.check:
        failures = check(report)
        if failures:
            print("\nQUALITY GATE FAILED:\n  " + "\n  ".join(failures))
            sys.exit(1)
        print("\nQuality gate passed.")


if __name__ == "__main__":
    main()
