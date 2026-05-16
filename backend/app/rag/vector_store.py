"""FAISS 向量存储。

简化设计：内存 FAISS + 元数据 list，启动时全量加载。
线上场景应换 Chroma / Milvus / 持久化 FAISS index。
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import faiss
import numpy as np

from ..detector import Document
from ..llm import get_embeddings


@dataclass
class ScoredDocument:
    doc: Document
    score: float  # cosine similarity (越大越相似)


class FaissStore:
    def __init__(self, dim: int | None = None):
        self.embeddings = get_embeddings()
        self.dim = dim or self.embeddings.dim
        self.index = faiss.IndexFlatIP(self.dim)
        self.docs: list[Document] = []

    def add(self, docs: Sequence[Document]) -> None:
        if not docs:
            return
        texts = [f"{d.title}\n{d.content}" for d in docs]
        vecs = self.embeddings.encode(texts)
        self.index.add(vecs)
        self.docs.extend(docs)

    def search(self, query: str, top_k: int = 5) -> list[ScoredDocument]:
        if not self.docs:
            return []
        vec = self.embeddings.encode([query])
        scores, idxs = self.index.search(vec, min(top_k, len(self.docs)))
        result = []
        for s, i in zip(scores[0], idxs[0]):
            if i < 0:
                continue
            result.append(ScoredDocument(doc=self.docs[int(i)], score=float(s)))
        return result

    def __len__(self) -> int:
        return len(self.docs)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        # 用 bytes 走 Python IO，避开 Windows 下 faiss 的 fopen 对非 ASCII 路径不友好
        buf = faiss.serialize_index(self.index)
        (path / "index.faiss").write_bytes(bytes(buf))
        with (path / "docs.pkl").open("wb") as f:
            pickle.dump(self.docs, f)

    @classmethod
    def load(cls, path: str | Path) -> "FaissStore":
        path = Path(path)
        store = cls()
        raw = (path / "index.faiss").read_bytes()
        store.index = faiss.deserialize_index(np.frombuffer(raw, dtype=np.uint8))
        if store.index.d != store.dim:
            raise ValueError(
                f"FAISS index dim mismatch: index={store.index.d}, embeddings={store.dim}"
            )
        with (path / "docs.pkl").open("rb") as f:
            store.docs = pickle.load(f)
        return store
