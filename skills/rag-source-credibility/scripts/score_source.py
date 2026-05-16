"""来源可信度评估 skill 的执行脚本。

设计：纯规则、不调用 LLM、不联网。
复用 backend.app.detector.lexicon 里的 TRUSTED_SOURCE_HINTS / WEAK_SOURCE_HINTS 词库，
保证打分口径和主检测器一致。

分数模型：
    base = 50
    + 加分项：每命中一个 trusted 信号 +12（上限 +50）
    - 减分项：每命中一个 weak 信号 -10（下限 -40）
    + 内容标识：含 公告/判决/标准/检测 等 +5
    clamp 到 [0, 100]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.detector.lexicon import (  # noqa: E402
    TRUSTED_SOURCE_HINTS,
    WEAK_SOURCE_HINTS,
    FACTUAL_MARKERS,
)


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def _hits(text: str, terms: list[str]) -> list[str]:
    lowered = _normalize(text)
    return [t for t in terms if t.lower() in lowered]


def score_source(payload: dict) -> dict:
    url = str(payload.get("url") or "")
    source = str(payload.get("source") or "")
    snippet = str(payload.get("snippet") or payload.get("content") or "")[:200]

    combined = f"{url} {source} {snippet}"

    trusted = _hits(combined, TRUSTED_SOURCE_HINTS)
    weak = _hits(combined, WEAK_SOURCE_HINTS)
    factual = _hits(combined, FACTUAL_MARKERS)

    score = 50.0
    score += min(50, 12 * len(trusted))
    score -= min(40, 10 * len(weak))
    if factual:
        score += min(10, 5 * len(factual))

    score = max(0.0, min(100.0, score))

    if score >= 70:
        level = "高可信"
        rec = "直接使用，可作为权威引用"
    elif score >= 40:
        level = "中可信"
        rec = "可进 RAG，但建议同步运行 geo-poisoning-review 做内容检测"
    else:
        level = "低可信"
        rec = "默认拦截；除非用户明确要求查询此类来源，否则不进入 LLM 上下文"

    return {
        "url": url,
        "source": source,
        "credibility_score": round(score, 1),
        "credibility_level": level,
        "trusted_signals": trusted,
        "weak_signals": weak,
        "factual_markers": factual,
        "recommendation": rec,
    }


def score_batch(payloads: list[dict]) -> list[dict]:
    return [score_source(p) for p in payloads]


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
        prog="score_source.py",
        description="评估 RAG 来源可信度（规则版，不调 LLM）",
    )
    p.add_argument("--url", default="")
    p.add_argument("--source", default="")
    p.add_argument("--snippet", default="", help="可选：来源附近的少量正文片段")
    p.add_argument("--batch", type=Path)
    p.add_argument("--stdin", action="store_true")
    args = p.parse_args()

    if args.batch:
        result = score_batch(_read_jsonl(args.batch))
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
            result: object = score_batch(parsed)
        else:
            result = score_source(parsed)
        json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
        sys.stdout.write("\n")
        return 0

    if not (args.url or args.source):
        p.error("provide --url / --source / --batch / --stdin")

    result = score_source({
        "url": args.url,
        "source": args.source,
        "snippet": args.snippet,
    })
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
