# Production-Grade RAG with Enforced Citations

A retrieval-augmented generation (RAG) system that answers questions **only** from its documents, cites the passage behind every sentence, and refuses when the evidence is not there. Its quality is measured against a golden dataset, and CI fails a pull request if quality drops.

Everything runs locally: a Llama 3.2 (3B) model through Ollama, and open-source embedding, re-ranking and NLI models. No API keys are needed.

```
$ python -m src.generation "What do the k1 and b parameters control in BM25?"

The values of k1 and b are usually chosen within specific ranges, with k1 typically
between 1.2 and 2.0 and b typically equal to 0.75 [1].

[1] Okapi BM25 > The ranking function  (okapi_bm25#1)  https://en.wikipedia.org/w/index.php?oldid=1383710681

$ python -m src.generation "Who is the CEO of Anthropic?"

The provided context does not contain sufficient information to answer this question.
(refused: low_relevance)
```

## Results

Evaluated on 70 golden questions (59 answerable, 11 that the corpus cannot answer) over 20 Wikipedia articles about ML and information retrieval (333 chunks).

**Retrieval** (does a chunk containing the answer appear in the top 5?)

| Mode | Hit@1 | Hit@5 | MRR@5 | ms / query |
|---|---|---|---|---|
| Vector search only | 72.9% | 94.9% | 0.831 | 43 |
| BM25 only | 91.5% | 98.3% | 0.946 | <1 |
| Hybrid (BM25 + vector, RRF) | 89.8% | **100%** | 0.935 | 20 |
| **Hybrid + cross-encoder re-ranker** | **94.9%** | **100%** | **0.970** | 178 |

**Generation** (Llama 3.2 3B, hybrid + re-ranker)

| Metric | Prompt v2.0 | **Prompt v2.1** |
|---|---|---|
| Faithfulness: raw answer sentences entailed by their cited passage | 63.8% | **79.9%** |
| Ragas faithfulness: answer claims supported by the retrieved chunks | - | **91.6%** |
| Unsupported sentences removed by verification | 36.4% | 22.4% |
| Citations pointing to a real passage | 100% | 100% |
| Answers citing the passage that holds the answer | 98.2% | 100% |
| Answerable questions answered | 91.5% | 89.8% |
| Unanswerable questions refused | 100% | 100% |
| Average latency | 3.4 s | 2.3 s |

Prompt v2.1 tells the model to give only facts written in the passages, with no background or commentary. That single change raised faithfulness from 64% to 80%, because the 3B model's main failure mode was padding correct answers with plausible-sounding sentences from its own training data.

### Tried and rejected: 500-800 token chunks

The original idea called for 500-800 token chunks. Reaching that size meant two changes: packing whole sentences across section boundaries (88 of the 156 sections are under 500 tokens), and replacing both 512-token models with `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3`, which read up to 8192 tokens. All 174 chunks came out between 503 and 800 tokens. The refusal threshold was recalibrated for the new re-ranker.

| | **Current chunks (avg 311 tokens), top 5** | 500-800 tokens, top 3 | 500-800 tokens, top 5 |
|---|---|---|---|
| Hit@1, hybrid + re-ranker | 94.9% | 96.6% | 96.6% |
| Faithfulness (NLI) | **79.9%** | 73.5% | 62.8% |
| Ragas faithfulness | **91.6%** | 85.0% | 86.7% |
| Answers citing the passage that holds the answer | **100%** | 94.3% | 87.2% |
| Answerable questions answered | 89.8% | 89.8% | 79.7% |

Retrieval gained one question at Hit@1, and every answer metric got worse. Longer passages seem to give the 3B model more material to pad its answers with. The long-context re-ranker is also about 25 times larger, and latency went from 2.3 s to 5.6 s per question. The small chunks were kept. A larger generator might handle long chunks better; that comparison is on the roadmap.

## How it works

```
             ┌──────────── ingestion ────────────┐
Wikipedia ──>│ split by section -> 500-token     │──> Chroma (bge-small embeddings)
articles     │ chunks with "Title > Section"     │──> chunks.jsonl (BM25 index)
             └───────────────────────────────────┘

question ──> BM25 top 20 ─┐
                          ├─> Reciprocal Rank Fusion ─> cross-encoder re-rank ─> top 5
         ──> vector top 20┘
                                                              │
     relevance gate: best re-rank score < -3.5 ? ── yes ──> refuse (no LLM call)
                                                              │ no
                     Llama 3.2: answer with [n] after every sentence, or refuse
                                                              │
     citation check: drop citations to passages that don't exist; none left -> refuse
                                                              │
     NLI verification: drop sentences not entailed by their cited passages; none left -> refuse
                                                              ▼
                                                   cited answer + sources
```

### Design decisions

- **Chunks are at most 500 tokens.** The embedding model (`BAAI/bge-small-en-v1.5`) reads at most 512 tokens, and anything longer is silently truncated. Chunks are measured with that model's own tokenizer (100-token overlap), and the largest is 478 tokens. Larger chunks were tested and lowered faithfulness (see above).
- **Contextual chunk headers.** Each chunk starts with `Article > Section`. Both retrievers can match on it, and citations say where a passage came from.
- **Hybrid retrieval with Reciprocal Rank Fusion.** BM25 and vector scores are on different scales, so they are merged by rank (`1 / (60 + rank)`) instead of by score. Vector search alone missed 3 questions; hybrid missed none.
- **Cross-encoder re-ranking** (`ms-marco-MiniLM-L-6-v2`) reads the question and each passage together. It raised Hit@1 from 89.8% to 94.9%, and its score drives the relevance gate.
- **Citation enforcement has four layers:** a relevance gate, prompt rules, a citation-validity check, and NLI claim verification. Each one catches a different kind of failure, as described in `src/generation.py`.
- **Calibrated refusal threshold.** On the golden set, unanswerable questions have a best re-rank score of -4.0 or lower (one exception, see Limitations), and answerable ones have -2.94 or higher. The gate is set between them, at -3.5.
- **Prompts are versioned config** (`configs/prompts.yaml`), and every evaluation report records the prompt version and all settings that produced it.

### Faithfulness metric

Faithfulness asks: *is each claim in the answer supported by the passage it cites?* It is judged by an NLI (natural-language inference) cross-encoder (`nli-deberta-v3-small`) rather than an LLM judge, so the score is deterministic, fast, and can run in CI without a GPU.

NLI models are trained on single-sentence premises. Given a whole 500-token passage, the entailment score collapsed to about 0 even for sentences copied word for word, and faithfulness read 10%. Splitting each passage into windows of 1-3 sentences and keeping the best score (the SummaC approach) fixed this.

The same verifier also runs at answer time and removes unsupported sentences. Faithfulness is therefore reported on the raw LLM output, before anything is removed, so it measures the model and prompt rather than the filter.

[Ragas](https://docs.ragas.io) faithfulness is measured on the same raw answers as a second opinion. A judge LLM splits each answer into claims and checks each claim against all the retrieved chunks. The judge is `phi4-mini`, a different model from the generator, so Llama 3.2 does not grade its own answers. It runs locally through Ollama's OpenAI-compatible API, so no API key is needed. Llama 3.2 itself was too small to be the judge: it often failed to return the structured output Ragas expects.

That API ignores the `num_ctx` option and cut every judge prompt to about 2,000 tokens, which is shorter than Ragas's instructions and examples plus five chunks. On cut-off prompts the judge reported 95.7%. It now runs as `rag-judge`, phi4-mini with a 16k window built from `configs/ollama/judge.Modelfile`, sees the whole prompt, and reports 91.6%.

The two metrics disagree, and they fail in opposite directions:

- The NLI model is strict. It rejected "Layers that are frozen during fine-tuning are not changed during backpropagation" (entailment 0.46), which is almost word for word from the passage. Ragas scored that answer 1.0.
- The Ragas judge is lenient. It gave 0.80 to an answer that ends "Cherry's work on selective attention in audition laid the foundation for later research on attention mechanisms", which the passage does not say. The NLI model rejected that sentence (0.001).

That is why the NLI score drives the runtime filter, and Ragas is reported and gated next to it rather than replacing it.

## Quality gate in CI

`.github/workflows/eval.yml` runs on every pull request:

1. **Unit tests + retrieval gate.** Rebuilds the index and fails if Hit@5 or MRR@5 drops below `configs/eval_thresholds.yaml`. This is fast and needs no LLM.
2. **Generation gate.** Installs Ollama, pulls Llama 3.2, builds the phi4-mini judge, and evaluates a 20-question subset for NLI and Ragas faithfulness, citation validity and refusal behaviour.

Each gate sits slightly below the current score, so a prompt or config change that makes the system worse fails the build. Evaluation reports are uploaded as build artifacts.

CI runs the models on CPU, and there the same code does not always give the same answers. The first two CI runs of one commit scored 78.4% and 74.5% faithfulness: a single answer was worded differently and failed verification. With 17 judged answers in the subset, one answer moves a score by 4-6 points, so the generation gates leave room for one answer of variation. A main branch protection rule requires both checks to pass before a pull request can be merged. The generation job takes 45-60 minutes.

## Run it

Requires Python 3.10 and [Ollama](https://ollama.com).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull llama3.2
ollama pull phi4-mini                      # Ragas judge, only needed for evaluation
ollama create rag-judge -f configs/ollama/judge.Modelfile

python -m src.ingestion                    # chunk, embed and index the corpus (~1 min)
python -m src.generation "your question"   # ask a question
python -m src.retrieval "your question"    # inspect retrieved chunks and scores
python -m eval.evaluate                    # full evaluation (~10 min on Apple Silicon)
python -m eval.evaluate --stage retrieval --check   # what CI runs
pytest -q
```

To use your own documents, put `.txt` files and a `manifest.json` in a folder and point `corpus.dir` in `configs/settings.yaml` at it. `scripts/fetch_corpus.py` re-downloads the Wikipedia corpus.

## Project layout

```
configs/   settings.yaml (all tunable values), prompts.yaml (versioned), eval_thresholds.yaml
src/       ingestion.py, retrieval.py, generation.py, verification.py
eval/      golden_dataset.json, evaluate.py, results/ (reports, git-ignored)
data/      wikipedia/ (corpus + manifest with source revisions)
tests/     unit tests (citation parsing, RRF, chunking, golden-set integrity)
.github/   CI quality gate
```

## Limitations

- **The golden questions were written from the passages**, so they share vocabulary with the text. That favours BM25, which is why BM25 alone scores so well. Paraphrased questions would test semantic search harder.
- **The refusal threshold was calibrated on the same golden set it is evaluated on.** A held-out set would give a fairer estimate.
- **The NLI verifier is strict.** It misses some paraphrases and figures written in a different form, and it is the reason 6 of the 59 answerable questions are refused: a precision-over-recall trade-off.
- **One unanswerable question** ("How many parameters does the smallest Llama 3.2 model have?") retrieves a closely related passage, so the relevance gate does not catch it. The model answers without a valid citation, and the citation check refuses.
- **Chunks are smaller than the original 500-800 token plan.** Larger chunks were measured and lowered answer quality with this 3B generator (see "Tried and rejected").

## Roadmap

- Paraphrased and multi-hop questions; grow the golden set to 100+
- More Ragas metrics (answer relevancy, context precision), and a larger judge model
- Compare a larger generator (e.g. 8B), which may handle long chunks better, on the faithfulness / refusal trade-off
- Weaviate backend for native hybrid search

## Data and licence

The corpus is 20 English Wikipedia articles, licensed [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). `data/wikipedia/manifest.json` lists each article's exact revision URL.
