"""Clause-level policy index with deterministic numpy cosine search."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    def fit_transform(self, texts: list[str]) -> np.ndarray: ...
    def transform(self, texts: list[str]) -> np.ndarray: ...


class HashingTfidfEmbedder:
    """Stable word hashing + corpus IDF; offline and dependency-light."""
    name = "hashing-tfidf"

    def __init__(self, n_features: int = 2048, idf: list[float] | None = None):
        self.n_features = n_features
        self.idf = np.asarray(idf, dtype=np.float32) if idf is not None else np.ones(n_features, dtype=np.float32)

    @staticmethod
    def _terms(text: str) -> list[str]:
        words = re.findall(r"[a-z0-9]+", text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]

    def _counts(self, text: str) -> dict[int, int]:
        counts: dict[int, int] = {}
        for term in self._terms(text):
            index = int.from_bytes(hashlib.sha256(term.encode()).digest()[:8], "big") % self.n_features
            counts[index] = counts.get(index, 0) + 1
        return counts

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        doc_freq = np.zeros(self.n_features, dtype=np.float64)
        rows = [self._counts(text) for text in texts]
        for row in rows:
            for index in row:
                doc_freq[index] += 1
        self.idf = np.log((1 + len(rows)) / (1 + doc_freq)).astype(np.float32) + 1
        return self._matrix(rows)

    def _matrix(self, rows: list[dict[int, int]]) -> np.ndarray:
        matrix = np.zeros((len(rows), self.n_features), dtype=np.float32)
        for i, row in enumerate(rows):
            for index, count in row.items():
                matrix[i, index] = (1 + np.log(count)) * self.idf[index]
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.maximum(norms, 1e-12)

    def transform(self, texts: list[str]) -> np.ndarray:
        return self._matrix([self._counts(text) for text in texts])


class SentenceTransformerEmbedder:
    """Lazy optional sentence-transformers adapter; tests never instantiate it."""
    name = "sentence-transformer"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.model_name)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)

    def transform(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True), dtype=np.float32)


def create_embedder(name: str | None = None, *, idf: list[float] | None = None) -> Embedder:
    choice = (name or os.getenv("EMBEDDER", "hashing-tfidf")).lower()
    if choice in {"hashing", "hashing-tfidf", "offline"}:
        return HashingTfidfEmbedder(idf=idf)
    if choice in {"sentence-transformer", "sentence_transformer", "minilm"}:
        return SentenceTransformerEmbedder()
    raise ValueError(f"Unsupported EMBEDDER: {choice}")


CLAUSE_RE = re.compile(r"^\[(RC-[A-Z0-9-]+)\]\s+(.+?)\s*$", re.MULTILINE)


def load_clauses(policy_dir: str | Path = "data/policies") -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for path in sorted(Path(policy_dir).glob("*.md")):
        if path.name.lower() == "readme.md":
            continue
        text = path.read_text(encoding="utf-8")
        for match in CLAUSE_RE.finditer(text):
            docs.append({"id": match.group(1), "text": match.group(2).strip(), "source_doc": path.name})
    ids = [item["id"] for item in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("Policy clause IDs must be globally unique")
    return docs


def build_index(policy_dir: str | Path = "data/policies", index_dir: str | Path | None = None,
                embedder_name: str | None = None) -> int:
    target = Path(index_dir or os.getenv("POLICY_INDEX_DIR", "data/index"))
    target.mkdir(parents=True, exist_ok=True)
    clauses = load_clauses(policy_dir)
    embedder = create_embedder(embedder_name)
    vectors = embedder.fit_transform([item["text"] for item in clauses])
    np.save(target / "vectors.npy", vectors, allow_pickle=False)
    metadata = {"embedder": embedder.name, "dimensions": int(vectors.shape[1]),
                "clauses": clauses, "idf": embedder.idf.tolist() if isinstance(embedder, HashingTfidfEmbedder) else None}
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return len(clauses)


def search_policy(query: str, k: int = 5, index_dir: str | Path | None = None) -> list[dict]:
    target = Path(index_dir or os.getenv("POLICY_INDEX_DIR", "data/index"))
    metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    vectors = np.load(target / "vectors.npy", allow_pickle=False)
    embedder = create_embedder(metadata["embedder"], idf=metadata.get("idf"))
    query_vector = embedder.transform([query])[0]
    scores = vectors @ query_vector
    order = np.argsort(-scores, kind="stable")[:max(0, k)]
    clauses = metadata["clauses"]
    return [{"id": clauses[int(i)]["id"], "text": clauses[int(i)]["text"],
             "source_doc": clauses[int(i)]["source_doc"], "score": float(scores[int(i)])} for i in order]


def policy_ids(index_dir: str | Path | None = None) -> set[str]:
    target = Path(index_dir or os.getenv("POLICY_INDEX_DIR", "data/index"))
    try:
        metadata = json.loads((target / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    return {clause["id"] for clause in metadata.get("clauses", [])}


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Build the synthetic policy clause index")
    parser.add_argument("build", nargs="?", default="build")
    parser.add_argument("--embedder", default=None)
    args = parser.parse_args()
    count = build_index(embedder_name=args.embedder)
    print(f"Indexed {count} policy clauses with {args.embedder or os.getenv('EMBEDDER', 'hashing-tfidf')}")
