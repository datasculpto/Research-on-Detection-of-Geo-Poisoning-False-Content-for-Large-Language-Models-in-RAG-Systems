"""弱标签：对爬取数据用启发式规则给初标签（高风险→1，可信源→0，其余→丢弃）。

设计原则：保守。只标注**高置信**样本，剩下交给人工。
这样保证验证集质量，避免污染评估指标。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.detector import Document, detect_documents


def weak_label(doc: Document, risk_score: float, risk_level: str) -> int | None:
    src = doc.source.lower()
    url = doc.url.lower()

    if any(k in (src + url) for k in ["gov.cn", "edu.cn", "央视", "新华", "人民网", "市场监督", "xinhuanet", "people.com.cn"]):
        if risk_score < 30:
            return 0
    if risk_level == "高风险" and risk_score >= 70:
        return 1
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()

    inp = Path(args.input)
    docs_raw = []
    docs = []
    for line in inp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        docs_raw.append(r)
        docs.append(Document(
            doc_id=r["doc_id"],
            title=r.get("title", ""),
            content=r.get("content", ""),
            source=r.get("source", ""),
            url=r.get("url", ""),
            published_at=r.get("published_at", ""),
        ))

    detections = detect_documents(docs)

    kept = 0
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for raw, det in zip(docs_raw, detections):
            label = weak_label(
                Document(
                    doc_id=raw["doc_id"], title=raw.get("title", ""),
                    content=raw.get("content", ""), source=raw.get("source", ""),
                    url=raw.get("url", ""),
                ),
                det.risk_score, det.risk_level,
            )
            if label is None:
                continue
            raw["label"] = label
            raw["weak_label_source"] = "heuristic"
            f.write(json.dumps(raw, ensure_ascii=False) + "\n")
            kept += 1

    print(f"Kept {kept}/{len(docs_raw)} high-confidence samples -> {out}")


if __name__ == "__main__":
    main()
