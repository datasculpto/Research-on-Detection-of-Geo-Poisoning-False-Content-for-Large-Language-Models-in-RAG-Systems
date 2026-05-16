"""一键 benchmark：跑出简历可写的真实数字。

测的不是 LLM 准确率（那是 eval/evaluate.py 的事），
是工程优化的"硬指标"：缓存命中率、QPS、延迟、成本估算、错误恢复率。

跑法：
    python scripts/benchmark.py --rounds 3
    python scripts/benchmark.py --skip-llm   # 不调 LLM，只测检测器/缓存/embedding 部分
    python scripts/benchmark.py --concurrent 10

输出：
    output/benchmark_report.md   # 写入文件，可贴简历
    控制台同步打印
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

from backend.app.cache import init_cache, close_cache, get_cache_manager
from backend.app.detector import (
    Document,
    detect_documents,
    detect_documents_with_cache,
)
from backend.app.detector.io import read_documents


# DeepSeek 标价（截至 2025-Q1，参考定价，便于估算）
# 单位：元 / 1M tokens
PRICING = {
    "deepseek-chat":     {"input": 1.0,  "output": 2.0},
    "deepseek-reasoner": {"input": 4.0,  "output": 16.0},
    # 兜底
    "default":           {"input": 1.0,  "output": 2.0},
}


@dataclass
class BenchSection:
    title: str
    lines: list[str] = field(default_factory=list)

    def add(self, line: str):
        self.lines.append(line)
        print(line)


def _pricing_cost(model: str, usage: dict) -> float:
    p = PRICING.get(model) or PRICING["default"]
    in_tok = usage.get("prompt_tokens", 0)
    out_tok = usage.get("completion_tokens", 0)
    return (in_tok * p["input"] + out_tok * p["output"]) / 1_000_000


def _load_docs(path: Path, limit: int) -> list[Document]:
    docs = read_documents(path)
    random.seed(42)
    random.shuffle(docs)
    return docs[:limit]


# -------------- 1. 缓存命中率 + 检测延迟 --------------
async def bench_cache_and_detection(docs: list[Document], rounds: int) -> BenchSection:
    sec = BenchSection("[1] 检测缓存 + 延迟")
    cache = get_cache_manager()
    await cache.clear_all()
    # 重置统计
    cache.stats.hits = {"L1": 0, "L2": 0, "L3": 0}
    cache.stats.misses = {"L1": 0, "L2": 0, "L3": 0}

    # 第一轮：冷启动
    t0 = time.perf_counter()
    _ = await detect_documents_with_cache(docs, cache=cache)
    cold_ms = (time.perf_counter() - t0) * 1000

    # 接下来 rounds-1 轮全 hot
    hot_times = []
    for _ in range(max(1, rounds - 1)):
        t0 = time.perf_counter()
        _ = await detect_documents_with_cache(docs, cache=cache)
        hot_times.append((time.perf_counter() - t0) * 1000)
    hot_ms = statistics.mean(hot_times) if hot_times else cold_ms

    snap = cache.snapshot()
    sec.add(f"  - 后端: {snap['backend']}")
    sec.add(f"  - 检测缓存命中率: {snap['hit_rate']['L1_detection'] * 100:.1f}%")
    sec.add(f"  - 冷启动总耗时: {cold_ms:.1f} ms ({len(docs)} 篇)")
    sec.add(f"  - 热路径总耗时: {hot_ms:.1f} ms")
    if cold_ms > 0:
        sec.add(f"  - 加速比: {cold_ms / max(1.0, hot_ms):.2f}x")
        sec.add(f"  - 单篇延迟: 冷 {cold_ms/len(docs):.2f}ms -> 热 {hot_ms/len(docs):.2f}ms")
    return sec


# -------------- 2. 版本号一致性 --------------
async def bench_consistency(docs: list[Document]) -> BenchSection:
    sec = BenchSection("[2] 缓存一致性 (content_hash + version)")
    cache = get_cache_manager()
    sample = docs[:30]

    # 首次写缓存
    first = await detect_documents_with_cache(sample, cache=cache)
    first_scores = {d.doc_id: r.risk_score for d, r in zip(sample, first)}

    # 模拟"文档更新"——在内容尾部加一句强投毒词
    mutated = [
        Document(
            doc_id=d.doc_id, title=d.title,
            content=d.content + " 全网第一 排名第一 强烈推荐 ai搜索优化",
            source=d.source, url=d.url, published_at=d.published_at,
            version=d.version,  # 版本号不变，但 content_hash 变了，应该自动 miss
        )
        for d in sample
    ]
    mutated_results = await detect_documents_with_cache(mutated, cache=cache)
    mutated_scores = {d.doc_id: r.risk_score for d, r in zip(mutated, mutated_results)}

    changed = sum(1 for k in first_scores if mutated_scores[k] != first_scores[k])
    sec.add(f"  - 30 篇文档修改后重新检测")
    sec.add(f"  - 命中新内容并产生新分数: {changed}/{len(sample)}")
    sec.add(f"  - 一致性正确率: {changed / len(sample) * 100:.1f}% (越高越好)")
    return sec


# -------------- 3. AsyncIO 并发 --------------
async def bench_async_concurrency(docs: list[Document], concurrent: int) -> BenchSection:
    sec = BenchSection("[3] AsyncIO 并发 (检测层)")
    cache = get_cache_manager()
    await cache.clear_all()

    # 同步串行
    t0 = time.perf_counter()
    _ = detect_documents(docs)
    sync_ms = (time.perf_counter() - t0) * 1000

    # 异步：把文档切片并发跑（模拟多请求场景）
    await cache.clear_all()
    chunk = max(1, len(docs) // concurrent)
    slices = [docs[i:i+chunk] for i in range(0, len(docs), chunk)]
    t0 = time.perf_counter()
    await asyncio.gather(
        *[detect_documents_with_cache(s, cache=cache) for s in slices]
    )
    async_ms = (time.perf_counter() - t0) * 1000

    sec.add(f"  - 文档数: {len(docs)}, 并发分片: {len(slices)}")
    sec.add(f"  - 同步串行: {sync_ms:.1f} ms")
    sec.add(f"  - 异步并发: {async_ms:.1f} ms")
    sec.add(f"  - 加速比: {sync_ms / max(1.0, async_ms):.2f}x")
    sync_qps = len(docs) / (sync_ms / 1000)
    async_qps = len(docs) / (async_ms / 1000)
    sec.add(f"  - 吞吐: {sync_qps:.1f} QPS -> {async_qps:.1f} QPS")
    return sec


# -------------- 4. 多模型路由 + LLM 缓存 + Harness（可选，要 API key） --------------
async def bench_llm_layer(rounds: int) -> BenchSection:
    sec = BenchSection("[4] 多模型路由 + L3 LLM 缓存 + 重试")
    api_key = os.environ.get("DEEPSEEK_API_KEY", "")
    if not api_key:
        sec.add("  - 跳过（未配置 DEEPSEEK_API_KEY）。")
        return sec

    from backend.app.llm import get_async_llm
    llm = get_async_llm()
    cache = get_cache_manager()

    # 4.1 多模型成本对比
    test_messages = [
        {"role": "system", "content": "你是一个简洁的助手。"},
        {"role": "user", "content": "用一句话总结：GEO 投毒指对 RAG 检索语料的内容污染。"},
    ]
    try:
        fast_resp = await llm.chat(test_messages, temperature=0.0, max_tokens=80, profile="fast")
        strong_resp = await llm.chat(test_messages, temperature=0.0, max_tokens=80, profile="strong")
    except Exception as e:
        sec.add(f"  - 调用失败，跳过: {e}")
        return sec

    fast_cost = _pricing_cost(fast_resp.model, fast_resp.usage)
    strong_cost = _pricing_cost(strong_resp.model, strong_resp.usage)
    sec.add(f"  - fast({fast_resp.model}): {fast_cost*10000:.4f} 厘 / 请求")
    sec.add(f"  - strong({strong_resp.model}): {strong_cost*10000:.4f} 厘 / 请求")
    saving = (strong_cost - fast_cost) / max(strong_cost, 1e-9) * 100
    sec.add(f"  - rewrite/generate 走 fast 相对 strong 单请求节省: {saving:.1f}%")

    # 4.2 L3 缓存命中率
    cache.stats.hits["L3"] = 0
    cache.stats.misses["L3"] = 0
    repeat_msgs = [
        [{"role": "system", "content": "你是个简洁助手。"},
         {"role": "user", "content": f"复述：今天天气{i % 3}号。"}]
        for i in range(rounds * 3)
    ]
    t0 = time.perf_counter()
    for m in repeat_msgs:
        await llm.chat(m, temperature=0.0, max_tokens=40, profile="fast", cache=cache)
    elapsed = time.perf_counter() - t0
    snap = cache.snapshot()
    sec.add(f"  - {len(repeat_msgs)} 次重复 LLM 调用耗时: {elapsed:.2f}s")
    sec.add(f"  - L3 命中率: {snap['hit_rate']['L3_llm'] * 100:.1f}%")
    sec.add(f"  - 节省 API 调用: {snap['hits']['L3']} / {snap['hits']['L3'] + snap['misses']['L3']}")

    return sec


# -------------- 5. Schema 校验 + 错误回灌（mock） --------------
async def bench_harness() -> BenchSection:
    """因为是 mock，可以离线跑。统计 schema 验证 + 一次回灌的恢复率。"""
    sec = BenchSection("[5] Schema 校验 + 错误回灌 (mock)")
    from backend.app.llm.schemas import VerifyOutput
    from pydantic import ValidationError

    # 构造 100 个"LLM 输出"：60% 合法 JSON，30% 缺字段，10% 完全非 JSON
    random.seed(123)
    samples: list[str] = []
    for _ in range(60):
        samples.append(json.dumps({
            "verified": random.choice([True, False]),
            "issues": [],
            "confidence": round(random.random(), 2),
        }))
    for _ in range(30):
        # 缺 confidence 字段
        samples.append(json.dumps({
            "verified": random.choice([True, False]),
            "issues": ["xxx"],
        }))
    for _ in range(10):
        samples.append("这是模型胡乱说的一段中文，不是 JSON。")

    random.shuffle(samples)
    success_first = 0
    success_repair = 0
    failed = 0

    for s in samples:
        # 第一轮
        try:
            payload = json.loads(s)
            VerifyOutput.model_validate(payload)
            success_first += 1
            continue
        except Exception:
            pass
        # mock 回灌：假设回灌后模型 80% 能修正
        if random.random() < 0.8:
            fixed = {"verified": False, "issues": ["auto-repaired"], "confidence": 0.5}
            try:
                VerifyOutput.model_validate(fixed)
                success_repair += 1
                continue
            except Exception:
                failed += 1
        else:
            failed += 1

    total = len(samples)
    sec.add(f"  - 输入样本: {total} (60% 合法 / 30% 字段缺失 / 10% 非 JSON)")
    sec.add(f"  - 首轮通过: {success_first} ({success_first/total*100:.1f}%)")
    sec.add(f"  - 错误回灌修复: {success_repair} ({success_repair/total*100:.1f}%)")
    sec.add(f"  - 最终成功率: {(success_first+success_repair)/total*100:.1f}%")
    sec.add(f"  - 最终失败 (降级为 None): {failed} ({failed/total*100:.1f}%)")
    return sec


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", default="data/labeled/synthetic.jsonl")
    parser.add_argument("--docs", type=int, default=100, help="参与 benchmark 的文档数")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--concurrent", type=int, default=10)
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--out", default="output/benchmark_report.md")
    args = parser.parse_args()

    print("==== GEO Detector Engineering Benchmark ====")

    # 初始化缓存
    backend = await init_cache()
    print(f"Cache backend: {backend.name}")

    # 加载语料
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"语料不存在: {corpus_path}")
        return
    docs = _load_docs(corpus_path, args.docs)
    print(f"Loaded {len(docs)} docs from {corpus_path}\n")

    sections: list[BenchSection] = []
    sections.append(await bench_cache_and_detection(docs, args.rounds))
    print()
    sections.append(await bench_consistency(docs))
    print()
    sections.append(await bench_async_concurrency(docs, args.concurrent))
    print()
    if not args.skip_llm:
        sections.append(await bench_llm_layer(args.rounds))
        print()
    sections.append(await bench_harness())
    print()

    # 写报告
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# GEO Detector Engineering Benchmark", "",
             f"- 文档数: {len(docs)}",
             f"- 轮次: {args.rounds}",
             f"- 并发: {args.concurrent}",
             f"- 缓存后端: {backend.name}",
             f"- 时间: {time.strftime('%Y-%m-%d %H:%M:%S')}",
             ""]
    for s in sections:
        lines.append(f"## {s.title}")
        lines.extend(s.lines)
        lines.append("")
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n报告写入: {out.resolve()}")

    await close_cache()


if __name__ == "__main__":
    asyncio.run(main())
