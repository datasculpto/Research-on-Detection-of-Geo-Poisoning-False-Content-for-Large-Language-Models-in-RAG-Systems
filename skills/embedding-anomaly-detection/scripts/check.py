"""Embedding 异常检测 skill 的执行脚本。

调用 backend.app.detector.detect_retrieval_anomalies。

输入格式：
- CLI --batch: JSONL，每行 {doc_id, title, content, recall_score}
- CLI --stdin: 单 JSON {"query": "...", "docs": [{...}, ...]}
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    pass

from backend.app.detector import Document, detect_retrieval_anomalies  # noqa: E402
from backend.app.llm import get_embeddings  # noqa: E402


def _doc_with_score(d: dict, idx: int = 0) -> tuple[Document, float]:
    doc = Document(
        doc_id=str(d.get("doc_id") or f"d{idx}"),
        title=str(d.get("title") or ""),
        content=str(d.get("content") or d.get("text") or ""),
        source=str(d.get("source") or ""),
        url=str(d.get("url") or ""),
        published_at=str(d.get("published_at") or ""),
    )
    score = float(d.get("recall_score") or d.get("similarity") or d.get("score") or 0.0)
    return doc, score


def check(query: str, docs_with_scores: list[tuple[Document, float]]) -> list[dict]:
    emb = get_embeddings()
    results = detect_retrieval_anomalies(query, docs_with_scores, embeddings=emb)
    return [r.to_dict() for r in results]


def _read_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    p = argparse.ArgumentParser(
        prog="check.py",
        description="检测 RAG 检索结果中的 embedding 投毒（标题-正文/query 错位）",
    )
    p.add_argument("--query", help="用户查询")
    p.add_argument("--batch", type=Path, help="JSONL 路径，每行需含 recall_score 字段")
    p.add_argument("--stdin", action="store_true", help="从 stdin 读 {'query':..., 'docs':[...]} JSON")
    args = p.parse_args()

    if args.stdin:
        raw = sys.stdin.read().strip()
        if not raw:
            print("stdin is empty", file=sys.stderr)
            return 1
        payload = json.loads(raw)
        query = payload["query"]
        docs_with_scores = [_doc_with_score(d, i) for i, d in enumerate(payload.get("docs", []))]
    else:
        if not args.query:
            p.error("provide --query (with --batch) or --stdin")
        if args.batch is None:
            p.error("provide --batch when using --query")
        query = args.query
        raw_docs = _read_jsonl(args.batch)
        docs_with_scores = [_doc_with_score(d, i) for i, d in enumerate(raw_docs)]

    result = check(query, docs_with_scores)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
