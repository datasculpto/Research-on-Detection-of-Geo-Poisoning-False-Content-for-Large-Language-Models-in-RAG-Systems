"""GEO 投毒检测 skill 的执行脚本。

设计原则：
- 单文件可独立运行（agent 直接 `python scripts/detect.py ...` 调用）
- 输入支持 CLI 参数 / stdin JSON / 批量 JSONL
- 输出统一为 JSON，便于 agent 解析
- 直接复用 backend.app.detector 的检测能力，不重复实现

复用：
- backend/app/detector/core.py::detect_documents (批量 + 跨文档统计)
- backend/app/detector/core.py::detect_document  (单篇)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 把项目根目录加进 sys.path，使 skill 包能独立运行也能找到 backend 模块
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.detector import Document, detect_document, detect_documents  # noqa: E402


def _doc_from_dict(d: dict, idx: int = 0) -> Document:
    return Document(
        doc_id=str(d.get("doc_id") or d.get("id") or f"d{idx}"),
        title=str(d.get("title") or ""),
        content=str(d.get("content") or d.get("text") or ""),
        source=str(d.get("source") or ""),
        url=str(d.get("url") or ""),
        published_at=str(d.get("published_at") or ""),
    )


def detect_single(payload: dict) -> dict:
    """单篇检测；不做跨文档统计。"""
    doc = _doc_from_dict(payload)
    return detect_document(doc).to_dict()


def detect_batch(payloads: list[dict]) -> list[dict]:
    """批量检测；自动跨文档相似度 / SimHash / 同源爆发。"""
    docs = [_doc_from_dict(d, i) for i, d in enumerate(payloads)]
    return [r.to_dict() for r in detect_documents(docs)]


def _read_jsonl(path: Path) -> list[dict]:
    items: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="detect.py",
        description="GEO 投毒检测：单篇 / 批量。返回 risk_score / risk_level / findings。",
    )
    parser.add_argument("--title", default="", help="文档标题（单篇模式）")
    parser.add_argument("--content", default="", help="文档正文（单篇模式）")
    parser.add_argument("--source", default="", help="来源")
    parser.add_argument("--url", default="", help="链接")
    parser.add_argument("--published-at", default="", help="发布时间 YYYY-MM-DD")
    parser.add_argument("--batch", type=Path, help="批量模式：传入 JSONL 路径")
    parser.add_argument(
        "--stdin",
        action="store_true",
        help="从 stdin 读取 JSON（单 dict 或 list of dict）",
    )
    args = parser.parse_args()

    if args.batch:
        payloads = _read_jsonl(args.batch)
        result = detect_batch(payloads)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    if args.stdin:
        raw = sys.stdin.read().strip()
        if not raw:
            print("stdin is empty", file=sys.stderr)
            return 1
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            result: object = detect_batch(parsed)
        else:
            result = detect_single(parsed)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    if not args.content:
        parser.error("provide --content / --batch / --stdin")

    result = detect_single({
        "title": args.title,
        "content": args.content,
        "source": args.source,
        "url": args.url,
        "published_at": args.published_at,
    })
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
