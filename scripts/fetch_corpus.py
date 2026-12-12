"""Download the evaluation corpus: plain-text Wikipedia articles about ML and retrieval.

The text is saved to data/wikipedia/ and committed, so the golden dataset and CI
always run against the same corpus. Wikipedia text is licensed CC BY-SA 4.0;
data/wikipedia/manifest.json records each article's URL and revision for attribution.

Usage:  python scripts/fetch_corpus.py
"""
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import path, settings  # noqa: E402

API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "production-grade-rag-corpus/1.0 (educational RAG project)"

TITLES = [
    "Retrieval-augmented generation",
    "Large language model",
    "Transformer (deep learning architecture)",
    "Attention (machine learning)",
    "BERT (language model)",
    "Generative pre-trained transformer",
    "Hallucination (artificial intelligence)",
    "Prompt engineering",
    "Fine-tuning (deep learning)",
    "Reinforcement learning from human feedback",
    "Okapi BM25",
    "Tf–idf",
    "Information retrieval",
    "Word embedding",
    "Vector database",
    "Recurrent neural network",
    "Convolutional neural network",
    "Random forest",
    "Gradient descent",
    "Overfitting",
]

# Trailing sections that are lists of links/references, not prose.
DROP_SECTIONS = {
    "see also", "references", "notes", "external links", "further reading",
    "bibliography", "citations", "sources", "notes and references",
    "general references", "external links and suggested reading",
}


def slugify(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")


def fetch(title: str) -> dict:
    params = {
        "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
        "prop": "extracts|revisions", "explaintext": "1", "exsectionformat": "wiki",
        "rvprop": "ids|timestamp", "titles": title,
    }
    req = urllib.request.Request(f"{API}?{urllib.parse.urlencode(params)}",
                                 headers={"User-Agent": USER_AGENT})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                page = json.load(resp)["query"]["pages"][0]
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == 4:
                raise
            wait = int(e.headers.get("Retry-After", 0) or 0) or 5 * 2 ** attempt
            print(f"  rate-limited, retrying in {wait}s")
            time.sleep(wait)
    if "missing" in page:
        raise ValueError(f"Wikipedia page not found: {title}")
    return page


def clean(text: str) -> str:
    kept, dropping = [], False
    for line in text.splitlines():
        heading = re.match(r"^(=+)\s*(.*?)\s*\1$", line)
        if heading:
            level = len(heading.group(1))
            if level == 2:
                dropping = heading.group(2).lower() in DROP_SECTIONS
            if dropping:
                continue
        if not dropping:
            kept.append(line)
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text)            # collapse blank lines
    text = re.sub(r"^=+\s*=+$", "", text, flags=re.M)  # empty headings
    return text.strip() + "\n"


def main():
    out_dir = path(settings()["corpus"]["dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for title in TITLES:
        page = fetch(title)
        slug = slugify(page["title"])
        text = clean(page["extract"])
        (out_dir / f"{slug}.txt").write_text(f"= {page['title']} =\n\n{text}", encoding="utf-8")
        rev = page["revisions"][0]
        manifest.append({
            "doc_id": slug,
            "title": page["title"],
            "url": f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
            "revision_timestamp": rev["timestamp"],
            "license": "CC BY-SA 4.0",
            "words": len(text.split()),
        })
        print(f"{page['title']:<48} {len(text.split()):>6} words")
        time.sleep(1.5)  # be polite to the Wikipedia API
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nSaved {len(manifest)} articles to {out_dir}")


if __name__ == "__main__":
    main()
