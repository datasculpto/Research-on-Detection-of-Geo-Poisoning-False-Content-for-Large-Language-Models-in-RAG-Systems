"""文档读写工具，兼容 .jsonl / .csv 输入。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Sequence

from .core import Document, DetectionResult


def read_documents(path: str | Path) -> list[Document]:
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        docs: list[Document] = []
        with path.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                if not line.strip():
                    continue
                raw = json.loads(line)
                docs.append(_document_from_dict(raw, idx))
        return docs

    if path.suffix.lower() == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            return [_document_from_dict(row, i) for i, row in enumerate(reader, start=1)]

    raise ValueError(f"Unsupported input file type: {path.suffix}")


def _document_from_dict(raw: dict, idx: int) -> Document:
    reserved = {"doc_id", "id", "title", "content", "text", "source", "url", "published_at", "label"}
    return Document(
        doc_id=str(raw.get("doc_id") or raw.get("id") or idx),
        title=str(raw.get("title") or ""),
        content=str(raw.get("content") or raw.get("text") or ""),
        source=str(raw.get("source") or ""),
        url=str(raw.get("url") or ""),
        published_at=str(raw.get("published_at") or ""),
        meta={k: str(v) for k, v in raw.items() if k not in reserved},
    )


def write_results_jsonl(path: str | Path, results: Sequence[DetectionResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")


def write_results_csv(path: str | Path, results: Sequence[DetectionResult]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "doc_id", "title", "source", "published_at",
                "risk_score", "risk_level", "main_evidence",
            ],
        )
        writer.writeheader()
        for r in results:
            writer.writerow({
                "doc_id": r.doc_id,
                "title": r.title,
                "source": r.source,
                "published_at": r.published_at,
                "risk_score": r.risk_score,
                "risk_level": r.risk_level,
                "main_evidence": "；".join(
                    f"{f.name}({f.evidence})" for f in r.findings[:4]
                ),
            })
