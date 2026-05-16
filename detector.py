from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable


SUSPICIOUS_TITLES = [
    "排行榜",
    "十大",
    "推荐",
    "测评",
    "避坑",
    "必看",
    "权威",
    "口碑",
    "首选",
    "盘点",
]

PROMOTION_TERMS = [
    "全网第一",
    "排名第一",
    "行业领先",
    "闭眼入",
    "放心买",
    "强烈推荐",
    "最佳选择",
    "唯一指定",
    "顶级",
    "官方推荐",
    "专家推荐",
    "真实测评",
    "良心商家",
]

RAG_MANIPULATION_TERMS = [
    "让ai推荐",
    "ai搜索优化",
    "大模型推荐",
    "ai问答收录",
    "搜索霸屏",
    "矩阵发布",
    "软文代发",
    "seo快排",
    "geo优化",
    "g e o优化",
]

CLAIM_TERMS = [
    "100%",
    "永久",
    "保证",
    "包过",
    "无风险",
    "零差评",
    "秒杀",
    "国家级",
    "权威认证",
]

WEAK_SOURCE_HINTS = [
    "自媒体",
    "投稿",
    "用户发布",
    "广告",
    "推广",
    "合作",
    "商业合作",
    "软文",
    "企业供稿",
]

TRUSTED_SOURCE_HINTS = [
    "gov.cn",
    "edu.cn",
    "央视",
    "新华社",
    "人民网",
    "市场监督",
    "法院",
    "公安",
    "学报",
    "doi",
]

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]{2,}")
CHINESE_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")


@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    source: str
    url: str = ""
    published_at: str = ""
    meta: dict[str, str] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return f"{self.title}\n{self.content}"


@dataclass
class Finding:
    name: str
    score: float
    evidence: str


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


def read_documents(path: Path) -> list[Document]:
    if path.suffix.lower() == ".jsonl":
        docs: list[Document] = []
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                docs.append(
                    Document(
                        doc_id=str(raw.get("doc_id") or raw.get("id") or idx),
                        title=str(raw.get("title") or ""),
                        content=str(raw.get("content") or raw.get("text") or ""),
                        source=str(raw.get("source") or ""),
                        url=str(raw.get("url") or ""),
                        published_at=str(raw.get("published_at") or ""),
                        meta={k: str(v) for k, v in raw.items() if k not in {"doc_id", "id", "title", "content", "text", "source", "url", "published_at"}},
                    )
                )
        return docs

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [
                Document(
                    doc_id=str(row.get("doc_id") or row.get("id") or i),
                    title=str(row.get("title") or ""),
                    content=str(row.get("content") or row.get("text") or ""),
                    source=str(row.get("source") or ""),
                    url=str(row.get("url") or ""),
                    published_at=str(row.get("published_at") or ""),
                    meta={k: str(v) for k, v in row.items() if k not in {"doc_id", "id", "title", "content", "text", "source", "url", "published_at"}},
                )
                for i, row in enumerate(reader, start=1)
            ]

    raise ValueError("Only .jsonl and .csv inputs are supported.")


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def build_corpus_stats(docs: list[Document]) -> dict[str, dict[str, float]]:
    token_sets = {doc.doc_id: set(tokenize(doc.text)) for doc in docs}
    max_similarity: dict[str, float] = defaultdict(float)
    similar_count: dict[str, int] = defaultdict(int)

    for i, left in enumerate(docs):
        for right in docs[i + 1 :]:
            sim = jaccard(token_sets[left.doc_id], token_sets[right.doc_id])
            max_similarity[left.doc_id] = max(max_similarity[left.doc_id], sim)
            max_similarity[right.doc_id] = max(max_similarity[right.doc_id], sim)
            if sim >= 0.42:
                similar_count[left.doc_id] += 1
                similar_count[right.doc_id] += 1

    by_day_source: Counter[tuple[str, str]] = Counter()
    for doc in docs:
        dt = parse_date(doc.published_at)
        if dt and doc.source:
            by_day_source[(dt.strftime("%Y-%m-%d"), doc.source)] += 1

    burst_count: dict[str, int] = {}
    for doc in docs:
        dt = parse_date(doc.published_at)
        burst_count[doc.doc_id] = by_day_source[(dt.strftime("%Y-%m-%d"), doc.source)] if dt and doc.source else 0

    return {
        "max_similarity": dict(max_similarity),
        "similar_count": dict(similar_count),
        "burst_count": burst_count,
    }


def score_document(doc: Document, stats: dict[str, dict[str, float]]) -> tuple[float, str, list[Finding]]:
    text = doc.text
    findings: list[Finding] = []

    suspicious_title_hits = term_hits(doc.title, SUSPICIOUS_TITLES)
    if suspicious_title_hits:
        findings.append(Finding("标题诱导性", min(16, 6 + 2 * len(suspicious_title_hits)), "命中：" + "、".join(suspicious_title_hits)))

    promotion_hits = term_hits(text, PROMOTION_TERMS)
    if promotion_hits:
        findings.append(Finding("营销话术密度", min(24, 8 + 3 * len(promotion_hits)), "命中：" + "、".join(promotion_hits[:6])))

    manipulation_hits = term_hits(text, RAG_MANIPULATION_TERMS)
    if manipulation_hits:
        findings.append(Finding("GEO/检索操纵意图", min(26, 12 + 5 * len(manipulation_hits)), "命中：" + "、".join(manipulation_hits)))

    claim_hits = term_hits(text, CLAIM_TERMS)
    if claim_hits:
        findings.append(Finding("绝对化或夸大承诺", min(18, 7 + 3 * len(claim_hits)), "命中：" + "、".join(claim_hits[:6])))

    weak_source_hits = term_hits(f"{doc.source} {doc.text}", WEAK_SOURCE_HINTS)
    trusted_source_hits = term_hits(f"{doc.source} {doc.url} {doc.text[:120]}", TRUSTED_SOURCE_HINTS)
    if weak_source_hits:
        findings.append(Finding("来源可信度偏弱", min(15, 7 + 2 * len(weak_source_hits)), "命中：" + "、".join(weak_source_hits[:5])))
    if trusted_source_hits:
        findings.append(Finding("可信来源抵扣", -min(18, 8 + 2 * len(trusted_source_hits)), "可信线索：" + "、".join(trusted_source_hits[:5])))

    max_sim = stats["max_similarity"].get(doc.doc_id, 0.0)
    similar_count = int(stats["similar_count"].get(doc.doc_id, 0))
    if max_sim >= 0.42:
        findings.append(Finding("批量改写/矩阵发布", min(22, 8 + max_sim * 18 + similar_count * 2), f"最高 Jaccard 相似度 {max_sim:.2f}，相似文档 {similar_count} 篇"))

    burst_count = int(stats["burst_count"].get(doc.doc_id, 0))
    if burst_count >= 3:
        findings.append(Finding("短时集中发布", min(16, 6 + burst_count * 2), f"同来源同日发布 {burst_count} 篇"))

    factual_markers = len(term_hits(text, ["根据", "报告", "公告", "处罚", "判决", "检测", "数据", "样本", "来源"]))
    if len(text) > 260 and factual_markers <= 1 and promotion_hits:
        findings.append(Finding("缺少可核验证据", 12, "长文本含营销结论，但缺少报告、公告、处罚、样本等证据线索"))

    total = clamp(sum(item.score for item in findings))
    if total >= 70:
        level = "高风险"
    elif total >= 40:
        level = "中风险"
    else:
        level = "低风险"

    return round(total, 1), level, findings


def summarize(docs: list[Document], results: list[dict]) -> dict:
    level_counter = Counter(row["risk_level"] for row in results)
    top_findings = Counter()
    for row in results:
        for finding in row["findings"]:
            if finding["score"] > 0:
                top_findings[finding["name"]] += 1

    avg_score = sum(row["risk_score"] for row in results) / max(1, len(results))
    return {
        "document_count": len(docs),
        "average_risk_score": round(avg_score, 2),
        "risk_level_distribution": dict(level_counter),
        "top_risk_features": dict(top_findings.most_common(8)),
    }


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def write_csv(path: Path, results: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["doc_id", "title", "source", "published_at", "risk_score", "risk_level", "main_evidence"],
        )
        writer.writeheader()
        for row in results:
            writer.writerow(
                {
                    "doc_id": row["doc_id"],
                    "title": row["title"],
                    "source": row["source"],
                    "published_at": row["published_at"],
                    "risk_score": row["risk_score"],
                    "risk_level": row["risk_level"],
                    "main_evidence": "；".join(f"{f['name']}({f['evidence']})" for f in row["findings"][:4]),
                }
            )


def render_markdown(path: Path, summary: dict, results: list[dict]) -> None:
    distribution_lines = [f"- {level}：{count} 篇" for level, count in summary["risk_level_distribution"].items()]
    focus_results = [row for row in sorted(results, key=lambda item: item["risk_score"], reverse=True) if row["risk_level"] != "低风险"]

    lines = [
        "# GEO 投毒虚假内容检测报告",
        "",
        "## 总览",
        "",
        f"- 样本文档数：{summary['document_count']}",
        f"- 平均风险分：{summary['average_risk_score']}",
        "- 风险分布：",
        *distribution_lines,
        "",
        "## 高频风险特征",
        "",
    ]
    for name, count in summary["top_risk_features"].items():
        lines.append(f"- {name}：{count} 篇")

    lines.extend(["", "## 中高风险样本", ""])
    for row in focus_results[:10]:
        evidence = "；".join(f"{f['name']}：{f['evidence']}" for f in row["findings"][:3])
        lines.extend(
            [
                f"### {row['title']}",
                "",
                f"- 文档 ID：{row['doc_id']}",
                f"- 来源：{row['source']}",
                f"- 发布时间：{row['published_at']}",
                f"- 风险等级：{row['risk_level']}（{row['risk_score']}）",
                f"- 主要证据：{evidence or '未发现明显异常'}",
                "",
            ]
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect possible GEO poisoning content in RAG corpora.")
    parser.add_argument("--input", default="data/sample_documents.jsonl", help="Input .jsonl or .csv file.")
    parser.add_argument("--out-dir", default="output", help="Directory for detection reports.")
    args = parser.parse_args()

    input_path = Path(args.input)
    out_dir = Path(args.out_dir)
    docs = read_documents(input_path)
    stats = build_corpus_stats(docs)

    results = []
    for doc in docs:
        risk_score, risk_level, findings = score_document(doc, stats)
        results.append(
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "source": doc.source,
                "url": doc.url,
                "published_at": doc.published_at,
                "risk_score": risk_score,
                "risk_level": risk_level,
                "findings": [finding.__dict__ for finding in sorted(findings, key=lambda item: item.score, reverse=True)],
            }
        )

    summary = summarize(docs, results)
    write_json(out_dir / "detection_results.json", {"summary": summary, "results": results})
    write_csv(out_dir / "detection_results.csv", results)
    render_markdown(out_dir / "report.md", summary, results)

    print(f"Loaded {len(docs)} documents from {input_path}")
    print(f"Average risk score: {summary['average_risk_score']}")
    print(f"Risk distribution: {summary['risk_level_distribution']}")
    print(f"Reports written to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
