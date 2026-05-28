"""Layer 3 — Semantic memory: FAISS vector store for memory retrieval."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None

from app.config import Settings
from app.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class VectorSearchResult:
    memory_id: int
    similarity_score: float


class VectorStore:
    """FAISS-backed embedding store for semantic memory search."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.index_path = Path(settings.faiss_index_path)
        self.index_path.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._index: faiss.IndexFlatIP | None = None
        self._id_map: dict[int, int] = {}  # faiss_id -> memory_id
        self._reverse_map: dict[int, int] = {}  # memory_id -> faiss_id
        self._next_faiss_id = 0
        self._dimension: int | None = None
        self._load()

    @property
    def model(self):
        if SentenceTransformer is None:
            return None
        if self._model is None:
            logger.info("Loading embedding model: %s", self.settings.embedding_model)
            self._model = SentenceTransformer(self.settings.embedding_model)
        return self._model

    def _meta_path(self) -> Path:
        return self.index_path / "metadata.json"

    def _index_file(self) -> Path:
        return self.index_path / "index.faiss"

    def _load(self) -> None:
        meta_path = self._meta_path()
        index_file = self._index_file()
        if meta_path.exists() and index_file.exists():
            with open(meta_path) as f:
                meta = json.load(f)
            self._id_map = {int(k): int(v) for k, v in meta["id_map"].items()}
            self._reverse_map = {int(k): int(v) for k, v in meta["reverse_map"].items()}
            self._next_faiss_id = meta["next_faiss_id"]
            self._dimension = meta["dimension"]
            self._index = faiss.read_index(str(index_file))
            logger.info("Loaded FAISS index with %d vectors", self._index.ntotal)

    def _save(self) -> None:
        if self._index is None:
            return
        meta = {
            "id_map": self._id_map,
            "reverse_map": self._reverse_map,
            "next_faiss_id": self._next_faiss_id,
            "dimension": self._dimension,
        }
        with open(self._meta_path(), "w") as f:
            json.dump(meta, f)
        faiss.write_index(self._index, str(self._index_file()))

    def _ensure_index(self, dimension: int) -> None:
        if self._index is None:
            self._dimension = dimension
            self._index = faiss.IndexFlatIP(dimension)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.settings.embedding_model == "hash":
            return self._hash_encode(texts)

        try:
            model = self.model
            if model is None:
                return self._hash_encode(texts)
            embeddings = model.encode(texts, normalize_embeddings=True)
            return np.array(embeddings, dtype=np.float32)
        except Exception as exc:
            logger.warning("Embedding model unavailable; using hash embeddings: %s", exc)
            return self._hash_encode(texts)

    def _hash_encode(self, texts: list[str], dimension: int = 384) -> np.ndarray:
        vectors = np.zeros((len(texts), dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            words = re.findall(r"[a-z0-9]+", text.lower())
            for word in words:
                digest = hashlib.md5(word.encode("utf-8")).digest()
                index = int.from_bytes(digest[:4], "little") % dimension
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vectors[row, index] += sign

            norm = np.linalg.norm(vectors[row])
            if norm > 0:
                vectors[row] /= norm
        return vectors

    def add(self, memory_id: int, text: str) -> int:
        """Add a memory embedding. Returns the FAISS internal ID."""
        if memory_id in self._reverse_map:
            self.remove(memory_id)

        vector = self._encode([text])
        self._ensure_index(vector.shape[1])
        assert self._index is not None

        faiss_id = self._next_faiss_id
        self._index.add(vector)
        self._id_map[faiss_id] = memory_id
        self._reverse_map[memory_id] = faiss_id
        self._next_faiss_id += 1
        self._save()
        return faiss_id

    def remove(self, memory_id: int) -> None:
        """Remove memory from tracking maps. FAISS flat index doesn't support deletion."""
        faiss_id = self._reverse_map.pop(memory_id, None)
        if faiss_id is not None:
            self._id_map.pop(faiss_id, None)
            self._save()

    def search(self, query: str, top_k: int | None = None) -> list[VectorSearchResult]:
        if self._index is None or self._index.ntotal == 0:
            return []

        k = top_k or self.settings.vector_search_top_k
        k = min(k, self._index.ntotal)
        query_vector = self._encode([query])
        scores, indices = self._index.search(query_vector, k)

        results: list[VectorSearchResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            memory_id = self._id_map.get(int(idx))
            if memory_id is not None:
                results.append(
                    VectorSearchResult(memory_id=memory_id, similarity_score=float(score))
                )
        return results

    def rebuild_from_memories(self, memories: list[tuple[int, str]]) -> None:
        """Rebuild entire index from memory list."""
        if not memories:
            self._index = None
            self._id_map = {}
            self._reverse_map = {}
            self._next_faiss_id = 0
            self._save()
            return

        texts = [m[1] for m in memories]
        vectors = self._encode(texts)
        self._ensure_index(vectors.shape[1])
        assert self._index is not None

        self._index.reset()
        self._index.add(vectors)
        self._id_map = {}
        self._reverse_map = {}
        for faiss_id, (memory_id, _) in enumerate(memories):
            self._id_map[faiss_id] = memory_id
            self._reverse_map[memory_id] = faiss_id
        self._next_faiss_id = len(memories)
        self._save()
