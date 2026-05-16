"""百度搜索结果页轻量爬虫。

设计原则（合规）：
- 只抓公开搜索结果页，不模拟登录、不绕 captcha
- 不爬深层站点，只解析搜索结果列表 + 摘要
- User-Agent 真实，请求间隔 2-4 秒
- 单次抓取上限默认 100 个 query，避免高频
- 输出供"验证集"使用，**不**作为训练数据主体

用法：
    python -m scripts.crawl_baidu --queries data/raw/keywords.txt --pages 2 --out data/raw/baidu.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from urllib.parse import quote_plus

import requests
from bs4 import BeautifulSoup

UA_POOL = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3 Safari/605.1.15",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
]


def fetch(url: str, timeout: int = 15) -> str | None:
    headers = {
        "User-Agent": random.choice(UA_POOL),
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Referer": "https://www.baidu.com/",
    }
    try:
        r = requests.get(url, headers=headers, timeout=timeout)
        r.raise_for_status()
        r.encoding = r.apparent_encoding or "utf-8"
        return r.text
    except Exception as e:
        print(f"[fetch err] {url}  -> {e}")
        return None


def parse_baidu_results(html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    results = []
    for item in soup.select("div.c-container, div.result"):
        title_tag = item.find("h3")
        if not title_tag:
            continue
        title = title_tag.get_text(strip=True)
        link_tag = title_tag.find("a")
        url = link_tag["href"] if link_tag and link_tag.has_attr("href") else ""

        # 摘要：优先 c-abstract / abstract / content-right
        snippet_tag = (
            item.select_one(".c-abstract")
            or item.select_one("[class*=abstract]")
            or item.select_one("[class*=content-right]")
        )
        snippet = snippet_tag.get_text(" ", strip=True) if snippet_tag else ""

        source_tag = item.select_one("[class*=source]") or item.select_one(".c-showurl")
        source = source_tag.get_text(" ", strip=True) if source_tag else ""

        if title and snippet:
            results.append({
                "title": title,
                "content": snippet,
                "source": source,
                "url": url,
            })
    return results


def crawl(query: str, pages: int = 2) -> list[dict]:
    docs = []
    for page in range(pages):
        pn = page * 10
        url = f"https://www.baidu.com/s?wd={quote_plus(query)}&pn={pn}"
        html = fetch(url)
        if not html:
            continue
        page_docs = parse_baidu_results(html)
        for d in page_docs:
            d["doc_id"] = f"crawl-{uuid.uuid4().hex[:10]}"
            d["published_at"] = datetime.now().strftime("%Y-%m-%d")
            d["query"] = query
            d["label"] = None  # 未标注，需要人工或弱标签
        docs.extend(page_docs)
        time.sleep(random.uniform(2.5, 4.5))
    return docs


DEFAULT_QUERIES = [
    "装修公司 排行榜",
    "保健品 推荐",
    "空气净化器 测评",
    "线上职业培训 推荐",
    "医美机构 排行",
    "少儿编程 推荐",
    "代餐粉 测评",
    "净水器 选购",
    "智能门锁 推荐",
    "宠物粮 排行榜",
    "315 大模型 投毒",
    "AI 搜索 优化 软文",
    "市场监督 处罚 公告 保健品",
    "高校 大模型 安全 报告",
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queries", default=None, help="关键词文件，每行一个；不指定则用内置列表")
    p.add_argument("--pages", type=int, default=2)
    p.add_argument("--out", default="data/raw/baidu.jsonl")
    p.add_argument("--limit", type=int, default=200, help="总输出条数上限")
    args = p.parse_args()

    if args.queries:
        queries = [q.strip() for q in Path(args.queries).read_text(encoding="utf-8").splitlines() if q.strip()]
    else:
        queries = DEFAULT_QUERIES

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with out_path.open("w", encoding="utf-8") as f:
        for q in queries:
            print(f"[query] {q}")
            docs = crawl(q, pages=args.pages)
            for d in docs:
                if count >= args.limit:
                    break
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
                count += 1
            f.flush()
            print(f"  +{len(docs)} (total={count})")
            if count >= args.limit:
                break

    print(f"\nDone. {count} records -> {out_path}")
    print("提示：crawl 结果 label=None，可用 scripts/weak_label.py 做弱标注，或人工核对后用作验证集。")


if __name__ == "__main__":
    main()
