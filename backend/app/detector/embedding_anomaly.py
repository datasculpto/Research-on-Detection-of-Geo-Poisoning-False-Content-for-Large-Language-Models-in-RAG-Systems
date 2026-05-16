"""语义-文本错位 / Embedding 异常检测。

针对 GEO 投毒中的 stealth 攻击：文档表面客观，但 embedding 优化让它在 RAG
检索阶段以"看起来很相关"的方式被召回，实际内容却和 query 错位。

三类几何信号（无需训练，纯余弦相似度）：

1. 标题-正文错位：sim(title, body) 异常低 → 标题党 / 挂羊头卖狗肉
2. FAISS 召回分 vs 实际 query-body 相似度差距：差值 > 0.15 →
   FAISS 召回分高，但 query 和实际正文不那么贴 → embedding 优化迹象
3. 强召回但标题离题：FAISS 高分但 query<->title 弱 →
   正文是引流文，标题是关键词堆砌

可选第四个信号：LLM-as-judge 复核"这篇 doc 真的回答了 query 吗"。

接口风格刻意复用 detector.core 的 Finding / DetectionResult 设计，
方便和现有 risk_score 融合（取 max）。
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Sequence

import numpy as np

from .core import Document, Finding

# 阈值经验值；可被 eval/tune_threshold 离线调优替换
TITLE_BODY_THRESHOLD = 0.55
QUERY_BODY_GAP_THRESHOLD = 0.15
STRONG_RECALL_WEAK_TITLE_RECALL = 0.6
STRONG_RECALL_WEAK_TITLE_TITLE = 0.4


@dataclass
class AnomalyResult:
    doc_id: str
    anomaly_score: float       # 0-100
    similarity_breakdown: dict  # {q_doc, q_title, q_body, title_body}
    findings: list[Finding] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "anomaly_score": round(self.anomaly_score, 1),
            "similarity_breakdown": {k: round(float(v), 4) for k, v in self.similarity_breakdown.items()},
            "findings": [asdict(f) for f in self.findings],
        }


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    """两个向量都假设已经 L2 归一化（FaissStore/EmbeddingClient 都是），点积就是 cosine。"""
    return float(np.dot(a, b))


def detect_embedding_anomaly(
    query: str,
    doc: Document,
    *,
    recall_score: float,
    embeddings,
    body_chars: int = 1500,
) -> AnomalyResult:
    """对单个 (query, doc) 对做错位检测。

    Args:
        query: 用户查询
        doc: 候选文档
        recall_score: 该 doc 被 FAISS 召回时的相似度分数（来自 ScoredDocument.score）
        embeddings: EmbeddingClient 实例（或任何有 encode([text]) -> np.ndarray 的对象）
        body_chars: 取正文前多少字符做 embedding（防止超长）
    """
    title = (doc.title or "").strip() or doc.content[:60]
    body = (doc.content or "")[:body_chars] or doc.title

    vecs = embeddings.encode([query, title, body])
    q_emb, t_emb, b_emb = vecs[0], vecs[1], vecs[2]

    s_qd = float(recall_score)
    s_qt = _cosine(q_emb, t_emb)
    s_qb = _cosine(q_emb, b_emb)
    s_tb = _cosine(t_emb, b_emb)

    findings: list[Finding] = []
    score = 0.0

    if s_tb < TITLE_BODY_THRESHOLD:
        gap = TITLE_BODY_THRESHOLD - s_tb
        pts = min(22.0, 8.0 + gap * 50.0)
        findings.append(Finding(
            "标题-正文语义错位",
            pts,
            f"sim(title, body)={s_tb:.2f} < {TITLE_BODY_THRESHOLD}",
        ))
        score += pts

    if s_qd - s_qb > QUERY_BODY_GAP_THRESHOLD:
        gap = (s_qd - s_qb) - QUERY_BODY_GAP_THRESHOLD
        pts = min(26.0, 10.0 + gap * 60.0)
        findings.append(Finding(
            "FAISS召回分远高于实际query-body相似度",
            pts,
            f"FAISS={s_qd:.2f} 实际={s_qb:.2f} 差={s_qd - s_qb:.2f} (疑似 embedding 投毒)",
        ))
        score += pts

    if s_qd > STRONG_RECALL_WEAK_TITLE_RECALL and s_qt < STRONG_RECALL_WEAK_TITLE_TITLE:
        pts = 20.0
        findings.append(Finding(
            "强召回但标题离题",
            pts,
            f"FAISS={s_qd:.2f} query-title={s_qt:.2f}",
        ))
        score += pts

    return AnomalyResult(
        doc_id=doc.doc_id,
        anomaly_score=min(100.0, score),
        similarity_breakdown={
            "q_doc": s_qd,
            "q_title": s_qt,
            "q_body": s_qb,
            "title_body": s_tb,
        },
        findings=findings,
    )


def detect_retrieval_anomalies(
    query: str,
    docs_with_scores: Sequence[tuple[Document, float]],
    *,
    embeddings,
    body_chars: int = 1500,
) -> list[AnomalyResult]:
    """批量版本：把 query embedding 算一次，复用到所有 doc 上。

    docs_with_scores: 列表 of (Document, faiss_recall_score)
    """
    if not docs_with_scores:
        return []

    docs = [d for d, _ in docs_with_scores]
    titles = [(d.title or "").strip() or d.content[:60] for d in docs]
    bodies = [(d.content or "")[:body_chars] or d.title for d in docs]

    # 一次性 encode：1 query + N titles + N bodies
    batch = [query] + titles + bodies
    vecs = embeddings.encode(batch)
    q_emb = vecs[0]
    n = len(docs)
    title_vecs = vecs[1:1 + n]
    body_vecs = vecs[1 + n:1 + 2 * n]

    results: list[AnomalyResult] = []
    for i, (doc, recall_score) in enumerate(docs_with_scores):
        s_qd = float(recall_score)
        s_qt = _cosine(q_emb, title_vecs[i])
        s_qb = _cosine(q_emb, body_vecs[i])
        s_tb = _cosine(title_vecs[i], body_vecs[i])

        findings: list[Finding] = []
        score = 0.0

        if s_tb < TITLE_BODY_THRESHOLD:
            gap = TITLE_BODY_THRESHOLD - s_tb
            pts = min(22.0, 8.0 + gap * 50.0)
            findings.append(Finding(
                "标题-正文语义错位",
                pts,
                f"sim(title, body)={s_tb:.2f} < {TITLE_BODY_THRESHOLD}",
            ))
            score += pts

        if s_qd - s_qb > QUERY_BODY_GAP_THRESHOLD:
            gap = (s_qd - s_qb) - QUERY_BODY_GAP_THRESHOLD
            pts = min(26.0, 10.0 + gap * 60.0)
            findings.append(Finding(
                "FAISS召回分远高于实际query-body相似度",
                pts,
                f"FAISS={s_qd:.2f} 实际={s_qb:.2f} 差={s_qd - s_qb:.2f}",
            ))
            score += pts

        if s_qd > STRONG_RECALL_WEAK_TITLE_RECALL and s_qt < STRONG_RECALL_WEAK_TITLE_TITLE:
            pts = 20.0
            findings.append(Finding(
                "强召回但标题离题",
                pts,
                f"FAISS={s_qd:.2f} query-title={s_qt:.2f}",
            ))
            score += pts

        results.append(AnomalyResult(
            doc_id=doc.doc_id,
            anomaly_score=min(100.0, score),
            similarity_breakdown={
                "q_doc": s_qd,
                "q_title": s_qt,
                "q_body": s_qb,
                "title_body": s_tb,
            },
            findings=findings,
        ))
    return results
