"""Policy search (RAG): read the 8 policy PDFs, split into chunks, embed with
all-MiniLM-L6-v2 and store in a Chroma index saved to disk.

- Every chunk keeps its file name and policy title (for citations).
- Each chunk starts with its policy title, so a small chunk like "DC-1.4 ..." still
  knows it belongs to the duplicate charges policy (helps retrieval a lot).
- The index is built once and loaded from disk afterwards.

Build both chunk sizes:  python -m src.rag
"""
from __future__ import annotations

import re
import sys
from functools import lru_cache
from pathlib import Path

from src import config

CHUNK_SIZES = {"small": (300, 50), "large": (800, 100)}  # name -> (chunk_size, overlap)
DEFAULT_INDEX = "small"
NOISE = [
    re.compile(r"^\s*synthetic educational document, not official banking policy\.?\s*$", re.I),
    re.compile(r"^\s*This is a synthetic educational document, not official banking policy\.?\s*$", re.I),
    re.compile(r"^\s*Page \d+\s*$", re.I),
]


# ---------- Loading ----------
_RULE_START = re.compile(r"^[A-Z]{2}-1\.\d+\b")


def _is_heading(line: str) -> bool:
    return (len(line) < 40 and not line.endswith((".", ",", ";")) and line[:1].isupper()
            and not _RULE_START.match(line) and not line.startswith("Policy "))


def _unwrap(lines: list[str]) -> list[str]:
    """PDF text breaks lines mid-sentence. Join them back so each rule is one line.
    A new line starts at the title, a rule id (DC-1.3) or a short heading."""
    out: list[str] = []
    for line in lines:
        if not out or line.startswith("Policy "):
            out.append(line)
            continue
        prev = out[-1]
        if prev.startswith("Policy "):  # title may wrap onto one short extra line
            if len(line) < 25 and not line.endswith("."):
                out[-1] = f"{prev} {line}"
            else:
                out.append(line)
        elif _RULE_START.match(line) or _is_heading(line) or _is_heading(prev):
            out.append(line)
        else:
            out[-1] = f"{prev} {line}"
    return out


def load_policies(policy_dir: Path = config.POLICY_DIR) -> list[dict]:
    """Return [{file, title, text}] with the repeated disclaimer lines removed."""
    from pypdf import PdfReader

    docs = []
    for pdf in sorted(Path(policy_dir).glob("*.pdf")):
        raw = "\n".join(page.extract_text() or "" for page in PdfReader(pdf).pages)
        lines = [l.strip() for l in raw.splitlines() if l.strip() and not any(p.match(l) for p in NOISE)]
        lines = _unwrap(lines)
        title = next((l for l in lines if l.startswith("Policy ")), pdf.stem)
        body = "\n".join(l for l in lines if l != title)
        docs.append({"file": pdf.name, "title": title, "text": body})
    if not docs:
        raise FileNotFoundError(f"No policy PDFs found in {policy_dir}")
    return docs


def chunk_policies(docs: list[dict], chunk_size: int, overlap: int) -> list[dict]:
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap, separators=["\n\n", "\n", ". ", " "]
    )
    chunks = []
    for d in docs:
        for i, piece in enumerate(splitter.split_text(d["text"])):
            rule_ids = sorted(set(re.findall(r"\b[A-Z]{2}-1\.\d+\b", piece)))
            chunks.append({
                "id": f"{d['file']}::{chunk_size}::{i}",
                "text": f"{d['title']}\n{piece}",
                "file": d["file"],
                "title": d["title"],
                "rules": ", ".join(rule_ids),
            })
    return chunks


# ---------- Embeddings ----------
class Embedder:
    """Thin wrapper so tests can swap in a fake embedder (no model download)."""

    def __init__(self, model_name: str = config.EMBED_MODEL):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        return self.model.encode(texts, normalize_embeddings=True).tolist()


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    return Embedder()


# ---------- Index ----------
def _client(path: Path = config.CHROMA_DIR):
    import chromadb

    return chromadb.PersistentClient(path=str(path))


def build_index(name: str = DEFAULT_INDEX, embedder=None, path: Path = config.CHROMA_DIR, docs=None) -> int:
    """(Re)build one index. Returns the number of chunks stored."""
    size, overlap = CHUNK_SIZES[name]
    embedder = embedder or get_embedder()
    chunks = chunk_policies(docs or load_policies(), size, overlap)
    client = _client(path)
    try:
        client.delete_collection(f"policies_{name}")
    except Exception:
        pass
    col = client.create_collection(f"policies_{name}", metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        embeddings=embedder([c["text"] for c in chunks]),
        metadatas=[{k: c[k] for k in ("file", "title", "rules")} for c in chunks],
    )
    return len(chunks)


class PolicyRetriever:
    """Loads a saved index (building it only if it is missing) and searches it."""

    def __init__(self, name: str = DEFAULT_INDEX, embedder=None, path: Path = config.CHROMA_DIR):
        self.embedder = embedder or get_embedder()
        client = _client(path)
        names = [c.name if hasattr(c, "name") else c for c in client.list_collections()]
        if f"policies_{name}" not in names:
            build_index(name, embedder=self.embedder, path=path)
        self.col = client.get_collection(f"policies_{name}")

    def search(self, query: str, k: int = config.TOP_K) -> list[dict]:
        if not (query or "").strip():
            return []
        res = self.col.query(query_embeddings=self.embedder([query]), n_results=k)
        return [
            {"text": doc, "file": meta["file"], "title": meta["title"], "rules": meta["rules"],
             "score": round(1 - dist, 3)}  # cosine similarity, higher is closer
            for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])
        ]


    def file_chunks(self, file: str) -> list[dict]:
        """All chunks of one policy file, in order (used as a fallback for known categories)."""
        res = self.col.get(where={"file": file})
        rows = sorted(zip(res["ids"], res["documents"], res["metadatas"]), key=lambda r: int(r[0].rsplit("::", 1)[-1]))
        return [{"text": d, "file": m["file"], "title": m["title"], "rules": m["rules"], "score": None}
                for _, d, m in rows]


@lru_cache(maxsize=2)
def get_retriever(name: str = DEFAULT_INDEX) -> PolicyRetriever:
    """Use this in the app: loads once per process."""
    return PolicyRetriever(name)


if __name__ == "__main__":
    for n in CHUNK_SIZES:  # always rebuild both when run directly
        print(f"{n}: {build_index(n)} chunks saved to {config.CHROMA_DIR}")
    r = get_retriever()
    for hit in r.search("What counts as a duplicate charge?"):
        print(hit["score"], hit["file"], hit["rules"])
