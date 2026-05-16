"""把 synthetic.jsonl 全量灌入 FAISS。

调用方式：
    python -m scripts.build_index --input data/labeled/synthetic.jsonl --output data/rag_index
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

from backend.app.detector import Document
from backend.app.rag import FaissStore


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/labeled/synthetic.jsonl")
    p.add_argument("--output", default="data/rag_index")
    p.add_argument("--batch", type=int, default=10, help="每批入库的文档数")
    args = p.parse_args()

    inp = Path(args.input)
    if not inp.exists():
        raise SystemExit(f"input not found: {inp}")

    docs: list[Document] = []
    for line in inp.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        docs.append(Document(
            doc_id=r["doc_id"],
            title=r.get("title", ""),
            content=r.get("content", ""),
            source=r.get("source", ""),
            url=r.get("url", ""),
            published_at=r.get("published_at", ""),
        ))

    print(f"loaded {len(docs)} documents")

    store = FaissStore()
    print(f"embedding provider: {store.embeddings._provider}, dim: {store.dim}")

    t0 = time.time()
    for i in range(0, len(docs), args.batch):
        batch = docs[i : i + args.batch]
        store.add(batch)
        done = min(i + args.batch, len(docs))
        elapsed = time.time() - t0
        rate = done / elapsed if elapsed > 0 else 0
        eta = (len(docs) - done) / rate if rate > 0 else 0
        print(f"  [{done:4d}/{len(docs)}]  rate={rate:.1f} doc/s  eta={eta:.0f}s")

    store.save(args.output)
    print(f"\nDone. index saved to {args.output}/")
    print(f"  - index.faiss ({(Path(args.output) / 'index.faiss').stat().st_size / 1024:.1f} KB)")
    print(f"  - docs.pkl     ({(Path(args.output) / 'docs.pkl').stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
