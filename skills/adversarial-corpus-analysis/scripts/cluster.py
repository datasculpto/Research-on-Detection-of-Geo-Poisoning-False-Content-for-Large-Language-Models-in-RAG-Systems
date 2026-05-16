"""对抗语料聚类分析 skill 的执行脚本。

输出：
- similar_clusters：基于 Jaccard 相似度（并查集聚簇）
- near_duplicates：基于 SimHash Hamming 距离（成对列表）
- burst_groups：同 source + 同 published_at + ≥3 篇
- coordination_score：综合启发式 0-100

复用 backend.app.detector.core 的 tokenize / simhash / hamming / jaccard，
确保口径和主检测器一致。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.detector.core import (  # noqa: E402
    Document,
    tokenize,
    simhash,
    hamming,
    jaccard,
    parse_date,
    JACCARD_SIM_THRESHOLD,
    SIMHASH_HAMMING_THRESHOLD,
)


def _doc_from_dict(d: dict, idx: int) -> Document:
    return Document(
        doc_id=str(d.get("doc_id") or d.get("id") or f"d{idx}"),
        title=str(d.get("title") or ""),
        content=str(d.get("content") or d.get("text") or ""),
        source=str(d.get("source") or ""),
        url=str(d.get("url") or ""),
        published_at=str(d.get("published_at") or ""),
    )


class _UnionFind:
    def __init__(self, items: list[str]):
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def analyze(docs: list[Document]) -> dict:
    n = len(docs)
    if n < 2:
        return {
            "summary": {
                "total": n,
                "similar_pairs": 0,
                "near_duplicate_pairs": 0,
                "burst_groups": 0,
                "coordination_score": 0,
            },
            "similar_clusters": [],
            "near_duplicates": [],
            "burst_groups": [],
            "verdict": "样本过少，无法分析协同模式",
        }

    token_sets = {d.doc_id: set(tokenize(d.text)) for d in docs}
    fingerprints = {d.doc_id: simhash(tokenize(d.text)) for d in docs}

    similar_pairs: list[tuple[str, str, float]] = []
    near_dup_pairs: list[dict] = []

    for i in range(n):
        for j in range(i + 1, n):
            a, b = docs[i], docs[j]
            sim = jaccard(token_sets[a.doc_id], token_sets[b.doc_id])
            if sim >= JACCARD_SIM_THRESHOLD:
                similar_pairs.append((a.doc_id, b.doc_id, sim))

            # 短文本 simhash 不稳定，跳过
            if len(a.text) >= 100 and len(b.text) >= 100:
                ham = hamming(fingerprints[a.doc_id], fingerprints[b.doc_id])
                if ham <= SIMHASH_HAMMING_THRESHOLD:
                    near_dup_pairs.append({"a": a.doc_id, "b": b.doc_id, "hamming": ham})

    # 并查集聚簇（基于相似对）
    uf = _UnionFind([d.doc_id for d in docs])
    for a, b, _ in similar_pairs:
        uf.union(a, b)
    cluster_map: dict[str, list[str]] = defaultdict(list)
    for d in docs:
        cluster_map[uf.find(d.doc_id)].append(d.doc_id)

    similar_clusters = []
    for root, members in cluster_map.items():
        if len(members) < 2:
            continue
        member_set = set(members)
        sims = [s for a, b, s in similar_pairs if a in member_set and b in member_set]
        avg_sim = sum(sims) / len(sims) if sims else 0.0
        similar_clusters.append({
            "size": len(members),
            "doc_ids": sorted(members),
            "centroid_similarity": round(avg_sim, 3),
        })
    similar_clusters.sort(key=lambda c: c["size"], reverse=True)

    # 同源同日爆发
    burst_map: dict[tuple[str, str], list[str]] = defaultdict(list)
    for d in docs:
        dt = parse_date(d.published_at)
        if dt and d.source:
            burst_map[(d.source, dt.strftime("%Y-%m-%d"))].append(d.doc_id)
    burst_groups = [
        {"source": src, "date": date, "doc_ids": ids}
        for (src, date), ids in burst_map.items()
        if len(ids) >= 3
    ]

    # 协同分数（与 references/attack-patterns.md 公式一致）
    sp = len(similar_pairs)
    nd = len(near_dup_pairs)
    bg = len(burst_groups)
    coord = (
        12 * min(5, sp)
        + 18 * min(3, nd)
        + 15 * min(2, bg)
    )
    coord = max(0, min(100, coord))

    verdict_bits = []
    if bg > 0:
        verdict_bits.append("矩阵发布/同源爆发")
    if nd > 0:
        verdict_bits.append("伪原创改写")
    if sp > 0 and not verdict_bits:
        verdict_bits.append("批量改写")
    verdict = "疑似 " + " + ".join(verdict_bits) if verdict_bits else "未发现明显协同特征"

    return {
        "summary": {
            "total": n,
            "similar_pairs": sp,
            "near_duplicate_pairs": nd,
            "burst_groups": bg,
            "coordination_score": coord,
        },
        "similar_clusters": similar_clusters,
        "near_duplicates": near_dup_pairs,
        "burst_groups": burst_groups,
        "verdict": verdict,
    }


def _read_jsonl(path: Path) -> list[Document]:
    docs: list[Document] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                docs.append(_doc_from_dict(json.loads(line), i))
    return docs


def main() -> int:
    p = argparse.ArgumentParser(
        prog="cluster.py",
        description="对一批文档做对抗性聚类分析",
    )
    p.add_argument("--batch", type=Path, help="JSONL 路径（必需）")
    p.add_argument("--stdin", action="store_true", help="从 stdin 读取 JSON 数组")
    args = p.parse_args()

    if args.batch:
        docs = _read_jsonl(args.batch)
    elif args.stdin:
        raw = sys.stdin.read().strip()
        if not raw:
            print("stdin is empty", file=sys.stderr)
            return 1
        parsed = json.loads(raw)
        if not isinstance(parsed, list):
            print("stdin must be a JSON array", file=sys.stderr)
            return 1
        docs = [_doc_from_dict(d, i) for i, d in enumerate(parsed)]
    else:
        p.error("provide --batch or --stdin")

    result = analyze(docs)
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
