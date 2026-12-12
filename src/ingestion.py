"""Phase 1: load documents, split them into token-sized chunks, embed and store them.

Run:  python -m src.ingestion
"""
import json
import re
import shutil

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import path, settings
from src.models import embeddings, tokenizer

HEADER_BUDGET = 30  # tokens reserved for the "Title > Section" header on each chunk


def split_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Split an article into (title, [(section_name, section_text), ...]) on level-2 headings."""
    lines = text.splitlines()
    title = lines[0].strip("= ").strip()
    sections, name, buf = [], "Introduction", []
    for line in lines[1:]:
        heading = re.match(r"^==\s*([^=].*?)\s*==$", line)  # level-2 only
        if heading:
            if "".join(buf).strip():
                sections.append((name, "\n".join(buf).strip()))
            name, buf = heading.group(1), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((name, "\n".join(buf).strip()))
    return title, sections


def build_chunks() -> list[dict]:
    cfg = settings()["ingestion"]
    corpus_dir = path(settings()["corpus"]["dir"])
    manifest = {m["doc_id"]: m for m in json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))}

    tok = tokenizer()
    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tok,
        chunk_size=cfg["chunk_size_tokens"] - HEADER_BUDGET,
        chunk_overlap=cfg["chunk_overlap_tokens"],
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = []
    for file in sorted(corpus_dir.glob("*.txt")):
        doc_id = file.stem
        title, sections = split_sections(file.read_text(encoding="utf-8"))
        n = 0
        for section, body in sections:
            for piece in splitter.split_text(body):
                # Contextual header: each chunk says which article and section it came from,
                # which helps both retrievers and lets the LLM cite something meaningful.
                text = f"{title} > {section}\n{piece}"
                chunks.append({
                    "chunk_id": f"{doc_id}#{n}",
                    "doc_id": doc_id,
                    "title": title,
                    "section": section,
                    "url": manifest.get(doc_id, {}).get("url", ""),
                    "text": text,
                    "tokens": len(tok.encode(text, add_special_tokens=False)),
                })
                n += 1
    return chunks


def run_ingestion():
    vs_cfg = settings()["vector_store"]
    persist_dir = path(vs_cfg["persist_dir"])
    if persist_dir.exists():
        shutil.rmtree(persist_dir)  # full rebuild: re-running never duplicates chunks
    persist_dir.mkdir(parents=True)

    chunks = build_chunks()
    tokens = [c["tokens"] for c in chunks]
    print(f"Created {len(chunks)} chunks from {len({c['doc_id'] for c in chunks})} documents "
          f"(tokens per chunk: min {min(tokens)}, avg {sum(tokens) // len(tokens)}, max {max(tokens)})")

    with open(path(vs_cfg["chunks_file"]), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"Embedding with {settings()['ingestion']['embedding_model']}...")
    Chroma.from_documents(
        documents=[Document(page_content=c["text"],
                            metadata={k: c[k] for k in ("chunk_id", "doc_id", "title", "section")})
                   for c in chunks],
        ids=[c["chunk_id"] for c in chunks],
        embedding=embeddings(),
        collection_name=vs_cfg["collection"],
        collection_metadata={"hnsw:space": "cosine"},
        persist_directory=str(persist_dir),
    )
    print(f"Stored embeddings in {persist_dir}")


if __name__ == "__main__":
    run_ingestion()
