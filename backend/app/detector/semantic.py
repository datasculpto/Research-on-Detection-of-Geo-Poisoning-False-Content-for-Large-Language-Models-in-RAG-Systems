"""语义分类 baseline / 增强分类器。

设计目标：补足规则方案在隐蔽投毒上的盲区。

方法：
1. 用 DashScope text-embedding-v3 对每篇文档生成 1024 维向量
2. 训练 sklearn LogisticRegression（带 class_weight=balanced）
3. 输出每篇文档的「语义投毒概率」p ∈ [0,1]
4. 与规则风险分融合：final_score = max(rule_score, p * 100)

也作为独立模块被 detector / RAG / Agent 复用。
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Sequence

import numpy as np

from ..llm import get_embeddings


@dataclass
class SemanticResult:
    doc_id: str
    semantic_prob: float
    is_poison: bool


class SemanticClassifier:
    """基于文本 embedding + 浅层分类器的语义投毒检测器。

    选用 sklearn LogisticRegression：
    - 训练快（700 样本 < 1 秒）
    - 概率输出可解释（与规则分融合方便）
    - 模型 < 10KB，pickle 持久化
    """

    def __init__(self):
        self.embeddings = get_embeddings()
        self.model = None
        self.threshold = 0.5
        self._dim = self.embeddings.dim

    @staticmethod
    def _build_text(title: str, content: str, source: str = "") -> str:
        return f"{title}\n来源：{source}\n{content[:1000]}"

    def encode_documents(self, docs: Sequence[dict]) -> np.ndarray:
        texts = [self._build_text(d.get("title", ""), d.get("content", ""), d.get("source", "")) for d in docs]
        return self.embeddings.encode(texts)

    def fit(self, train_docs: Sequence[dict], labels: Sequence[int]) -> dict:
        from sklearn.linear_model import LogisticRegression

        X = self.encode_documents(train_docs)
        y = np.asarray(labels, dtype=int)
        self.model = LogisticRegression(
            max_iter=500, C=1.0, class_weight="balanced", random_state=42,
        )
        self.model.fit(X, y)
        train_pred = self.model.predict(X)
        acc = float((train_pred == y).mean())
        return {"train_size": len(y), "train_accuracy": round(acc, 4), "embedding_dim": self._dim}

    def predict_proba(self, docs: Sequence[dict]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("model not fitted; call fit() or load() first")
        X = self.encode_documents(docs)
        return self.model.predict_proba(X)[:, 1]

    def predict(self, docs: Sequence[dict]) -> list[SemanticResult]:
        probs = self.predict_proba(docs)
        out = []
        for d, p in zip(docs, probs):
            out.append(SemanticResult(
                doc_id=d.get("doc_id", ""),
                semantic_prob=float(p),
                is_poison=bool(p >= self.threshold),
            ))
        return out

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump({
                "model": self.model,
                "threshold": self.threshold,
                "dim": self._dim,
            }, f)

    @classmethod
    def load(cls, path: str | Path) -> "SemanticClassifier":
        with Path(path).open("rb") as f:
            state = pickle.load(f)
        clf = cls()
        clf.model = state["model"]
        clf.threshold = state.get("threshold", 0.5)
        clf._dim = state.get("dim", clf._dim)
        return clf
