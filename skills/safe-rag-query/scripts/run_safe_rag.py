"""端到端安全 RAG 问答 skill。

直接复用 backend.app.agent.build_rag_safety_graph 的 LangGraph 多步 Agent，
不重复实现检索/检测/决策/生成/核验流程。

需要满足的运行前置条件（缺失会在 stderr 给出提示）：
1. data/rag_index/ 存在 FAISS 索引；如不存在，可用 scripts/build_index.py 重建
2. .env 中配置好 LLM API key（DEEPSEEK_API_KEY / OPENAI_API_KEY 等）
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 提前加载 .env，让 LLM client 能读到 key
try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv(PROJECT_ROOT / ".env")
except Exception:
    pass

from backend.app.agent import build_rag_safety_graph  # noqa: E402
from backend.app.rag import FaissStore  # noqa: E402
from backend.app.core import settings  # noqa: E402


async def run_safe_rag(question: str, top_k: int = 6, threshold: float = 40.0) -> dict:
    index_path = PROJECT_ROOT / settings.RAG_INDEX_PATH
    if not (index_path / "index.faiss").exists():
        raise RuntimeError(
            f"FAISS index missing at {index_path}. "
            f"Run `python scripts/build_index.py` first."
        )

    store = FaissStore.load(index_path)
    graph = build_rag_safety_graph(store, top_k=top_k, threshold=threshold)
    final = await graph.ainvoke({"question": question})

    return {
        "question": final.get("question"),
        "answer": final.get("answer"),
        "used_doc_ids": [r.get("doc_id") for r in (final.get("filtered") or [])],
        "retrieved": final.get("retrieved", []),
        "blocked": final.get("blocked", []),
        "verification": final.get("verification", {}),
        "trace": final.get("trace", []),
        "attempts": final.get("attempts", 0),
    }


def _parse_input() -> dict:
    p = argparse.ArgumentParser(
        prog="run_safe_rag.py",
        description="端到端安全 RAG 问答（多步 Agent）",
    )
    p.add_argument("--question", help="用户问题")
    p.add_argument("--top-k", type=int, default=6)
    p.add_argument("--threshold", type=float, default=40.0, help="风险拦截阈值")
    p.add_argument("--stdin", action="store_true", help="从 stdin 读 JSON")
    args = p.parse_args()

    if args.stdin:
        raw = sys.stdin.read().strip()
        if not raw:
            print("stdin is empty", file=sys.stderr)
            sys.exit(1)
        payload = json.loads(raw)
        return {
            "question": payload["question"],
            "top_k": int(payload.get("top_k", 6)),
            "threshold": float(payload.get("threshold", 40.0)),
        }

    if not args.question:
        p.error("provide --question or --stdin")

    return {"question": args.question, "top_k": args.top_k, "threshold": args.threshold}


def main() -> int:
    params = _parse_input()
    try:
        result = asyncio.run(run_safe_rag(**params))
    except RuntimeError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
