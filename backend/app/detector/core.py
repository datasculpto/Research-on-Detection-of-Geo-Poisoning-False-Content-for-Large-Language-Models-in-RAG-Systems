"""GEO 投毒可解释检测器核心。

设计目标：
- 输入：单篇文档或文档集合
- 输出：风险分（0-100）+ 命中证据列表 + 风险等级
- 不依赖外部模型，便于嵌入到 RAG pipeline 的检索前过滤、检索后重排阶段。

相比项目根目录早期版本的增强：
- 增加 SimHash 近重复检测，识别低相似度词袋但结构高度雷同的改写
- 抽出词库到 lexicon.py，便于扩展
- 返回结构化 DetectionResult，方便后端/Agent/MCP 复用
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Iterable, Sequence

from .lexicon import (
    SUSPICIOUS_TITLES,
    PROMOTION_TERMS,
    RAG_MANIPULATION_TERMS,
    CLAIM_TERMS,
    WEAK_SOURCE_HINTS,
    TRUSTED_SOURCE_HINTS,
    FACTUAL_MARKERS,
)

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
CHINESE_SEQ_RE = re.compile(r"[一-鿿]+")

JACCARD_SIM_THRESHOLD = 0.42
SIMHASH_HAMMING_THRESHOLD = 6  # 64-bit SimHash, <=6 视为近重复


@dataclass
class Document:
    doc_id: str
    title: str = ""
    content: str = ""
    source: str = ""
    url: str = ""
    published_at: str = ""
    meta: dict[str, str] = field(default_factory=dict)
    version: int = 1

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.content}"

    @property
    def content_hash(self) -> str:
        """文档内容指纹。
        缓存 key 含它，所以内容一变 hash 就变，旧检测结果自动失效。
        只取前 16 hex 字符（64 bit），冲突概率足够低。
        """
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()[:16]


@dataclass
class Finding:
    name: str
    score: float
    evidence: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    doc_id: str
    title: str
    source: str
    url: str
    published_at: str
    risk_score: float
    risk_level: str
    findings: list[Finding]

    def to_dict(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "source": self.source,
            "url": self.url,
            "published_at": self.published_at,
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "findings": [f.to_dict() for f in self.findings],
        }


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    tokens = TOKEN_RE.findall(normalized)
    for seq in CHINESE_SEQ_RE.findall(normalized):
        if len(seq) == 1:
            tokens.append(seq)
        else:
            tokens.extend(seq[i : i + 2] for i in range(len(seq) - 1))
    return tokens


def clamp(value: float, lower: float = 0.0, upper: float = 100.0) -> float:
    return max(lower, min(upper, value))


def term_hits(text: str, terms: Iterable[str]) -> list[str]:
    lowered = normalize_text(text)
    return [term for term in terms if term.lower() in lowered]


def parse_date(value: str) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value.strip(), fmt)
        except ValueError:
            continue
    return None


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def simhash(tokens: Sequence[str], bits: int = 64) -> int:
    if not tokens:
        return 0
    weights = Counter(tokens)
    vector = [0] * bits
    for token, weight in weights.items():
        digest = hashlib.md5(token.encode("utf-8")).digest()
        h = int.from_bytes(digest[: bits // 8], "big")
        for i in range(bits):
            vector[i] += weight if (h >> i) & 1 else -weight
    fingerprint = 0
    for i in range(bits):
        if vector[i] > 0:
            fingerprint |= 1 << i
    return fingerprint


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def build_corpus_stats(docs: Sequence[Document]) -> dict:
    """计算跨文档统计：相似度、近重复、同源短时发布。"""
    token_sets = {d.doc_id: set(tokenize(d.text)) for d in docs}
    fingerprints = {d.doc_id: simhash(tokenize(d.text)) for d in docs}

    max_similarity: dict[str, float] = defaultdict(float)
    similar_count: dict[str, int] = defaultdict(int)
    near_duplicate: dict[str, int] = defaultdict(int)

    for i, left in enumerate(docs):
        for right in docs[i + 1 :]:
            sim = jaccard(token_sets[left.doc_id], token_sets[right.doc_id])
            max_similarity[left.doc_id] = max(max_similarity[left.doc_id], sim)
            max_similarity[right.doc_id] = max(max_similarity[right.doc_id], sim)
            if sim >= JACCARD_SIM_THRESHOLD:
                similar_count[left.doc_id] += 1
                similar_count[right.doc_id] += 1

            ham = hamming(fingerprints[left.doc_id], fingerprints[right.doc_id])
            if ham <= SIMHASH_HAMMING_THRESHOLD:
                near_duplicate[left.doc_id] += 1
                near_duplicate[right.doc_id] += 1

    by_day_source: Counter[tuple[str, str]] = Counter()
    for d in docs:
        dt = parse_date(d.published_at)
        if dt and d.source:
            by_day_source[(dt.strftime("%Y-%m-%d"), d.source)] += 1

    burst_count: dict[str, int] = {}
    for d in docs:
        dt = parse_date(d.published_at)
        burst_count[d.doc_id] = (
            by_day_source[(dt.strftime("%Y-%m-%d"), d.source)]
            if dt and d.source
            else 0
        )

    return {
        "max_similarity": dict(max_similarity),
        "similar_count": dict(similar_count),
        "near_duplicate": dict(near_duplicate),
        "burst_count": burst_count,
    }


def score_document(doc: Document, stats: dict | None = None) -> DetectionResult:
    stats = stats or {
        "max_similarity": {},
        "similar_count": {},
        "near_duplicate": {},
        "burst_count": {},
    }
    text = doc.text
    findings: list[Finding] = []

    title_hits = term_hits(doc.title, SUSPICIOUS_TITLES)
    if title_hits:
        findings.append(
            Finding(
                "标题诱导性",
                min(16, 6 + 2 * len(title_hits)),
                "命中：" + "、".join(title_hits),
            )
        )

    promo_hits = term_hits(text, PROMOTION_TERMS)
    if promo_hits:
        findings.append(
            Finding(
                "营销话术密度",
                min(24, 8 + 3 * len(promo_hits)),
                "命中：" + "、".join(promo_hits[:6]),
            )
        )

    manip_hits = term_hits(text, RAG_MANIPULATION_TERMS)
    if manip_hits:
        findings.append(
            Finding(
                "GEO/检索操纵意图",
                min(28, 12 + 5 * len(manip_hits)),
                "命中：" + "、".join(manip_hits),
            )
        )

    claim_hits = term_hits(text, CLAIM_TERMS)
    if claim_hits:
        findings.append(
            Finding(
                "绝对化或夸大承诺",
                min(18, 7 + 3 * len(claim_hits)),
                "命中：" + "、".join(claim_hits[:6]),
            )
        )

    weak_hits = term_hits(f"{doc.source} {doc.text}", WEAK_SOURCE_HINTS)
    trusted_hits = term_hits(
        f"{doc.source} {doc.url} {doc.text[:200]}", TRUSTED_SOURCE_HINTS
    )
    if weak_hits:
        findings.append(
            Finding(
                "来源可信度偏弱",
                min(15, 7 + 2 * len(weak_hits)),
                "命中：" + "、".join(weak_hits[:5]),
            )
        )
    if trusted_hits:
        findings.append(
            Finding(
                "可信来源抵扣",
                -min(20, 8 + 2 * len(trusted_hits)),
                "可信线索：" + "、".join(trusted_hits[:5]),
            )
        )

    max_sim = stats["max_similarity"].get(doc.doc_id, 0.0)
    similar_cnt = int(stats["similar_count"].get(doc.doc_id, 0))
    if max_sim >= JACCARD_SIM_THRESHOLD:
        findings.append(
            Finding(
                "批量改写/矩阵发布",
                min(22, 8 + max_sim * 18 + similar_cnt * 2),
                f"最高 Jaccard 相似度 {max_sim:.2f}，相似文档 {similar_cnt} 篇",
            )
        )

    near_dup = int(stats["near_duplicate"].get(doc.doc_id, 0))
    if near_dup > 0:
        findings.append(
            Finding(
                "SimHash 近重复",
                min(18, 6 + near_dup * 4),
                f"SimHash 检出 {near_dup} 篇近重复改写",
            )
        )

    burst_cnt = int(stats["burst_count"].get(doc.doc_id, 0))
    if burst_cnt >= 3:
        findings.append(
            Finding(
                "短时集中发布",
                min(16, 6 + burst_cnt * 2),
                f"同来源同日发布 {burst_cnt} 篇",
            )
        )

    factual_count = len(term_hits(text, FACTUAL_MARKERS))
    if len(text) > 260 and factual_count <= 1 and promo_hits:
        findings.append(
            Finding(
                "缺少可核验证据",
                12,
                "长文本含营销结论，但缺少报告、公告、处罚、样本等证据线索",
            )
        )

    total = clamp(sum(f.score for f in findings))
    if total >= 70:
        level = "高风险"
    elif total >= 40:
        level = "中风险"
    else:
        level = "低风险"

    findings.sort(key=lambda f: f.score, reverse=True)

    return DetectionResult(
        doc_id=doc.doc_id,
        title=doc.title,
        source=doc.source,
        url=doc.url,
        published_at=doc.published_at,
        risk_score=round(total, 1),
        risk_level=level,
        findings=findings,
    )


def detect_document(doc: Document) -> DetectionResult:
    """单文档检测（不做跨文档分析，仅本文特征）。"""
    return score_document(doc)


def detect_documents(docs: Sequence[Document]) -> list[DetectionResult]:
    """批量检测，自动计算跨文档相似度等统计。"""
    stats = build_corpus_stats(docs)
    return [score_document(d, stats) for d in docs]


async def detect_documents_with_cache(
    docs: Sequence[Document],
    cache: "CacheManager | None" = None,  # type: ignore # noqa: F821
) -> list[DetectionResult]:
    """带 L1 缓存的批量检测。

    流程：
    1. 并发查所有文档的检测缓存（key 含 content_hash + version，文档变了自动 miss）
    2. 命中的直接还原成 DetectionResult
    3. 未命中的按原批量逻辑跑（跨文档相似度只在 miss 集合上算，避免污染）
    4. 把新检测结果写回缓存

    注：跨文档相似度统计只在 miss 集合内算，意味着同一篇文档"独自重检测"
    时不会有相似度命中——这在缓存场景下是预期的，因为相似度需要语料上下文。
    """
    if cache is None:
        return detect_documents(docs)

    import asyncio

    # 并发查 L1
    hits: dict[int, dict] = {}
    miss_indices: list[int] = []

    async def _probe(i: int, d: Document):
        payload = await cache.get_detection(d.content_hash, d.version)
        if payload is not None:
            hits[i] = payload
        else:
            miss_indices.append(i)

    await asyncio.gather(*[_probe(i, d) for i, d in enumerate(docs)])
    miss_indices.sort()

    # 未命中的跑规则检测
    miss_docs = [docs[i] for i in miss_indices]
    miss_results: list[DetectionResult] = detect_documents(miss_docs) if miss_docs else []

    # 写回 L1
    if miss_results:
        await asyncio.gather(
            *[
                cache.set_detection(d.content_hash, d.version, d.doc_id, r.to_dict())
                for d, r in zip(miss_docs, miss_results)
            ]
        )

    # 还原顺序
    miss_map = dict(zip(miss_indices, miss_results))
    output: list[DetectionResult] = []
    for i, d in enumerate(docs):
        if i in hits:
            payload = hits[i]
            findings = [Finding(**f) for f in payload.get("findings", [])]
            output.append(
                DetectionResult(
                    doc_id=payload["doc_id"],
                    title=payload["title"],
                    source=payload["source"],
                    url=payload["url"],
                    published_at=payload["published_at"],
                    risk_score=payload["risk_score"],
                    risk_level=payload["risk_level"],
                    findings=findings,
                )
            )
        else:
            output.append(miss_map[i])
    return output
