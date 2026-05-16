"""真实网页采样：用 DuckDuckGo 搜索 → 抓取页面正文 → 写入 JSONL 待人工标注。

设计原则（合规）：
- 只抓公开搜索结果，不模拟登录
- 单 query ≤ 5 结果，单次运行总量 ≤ 100 篇
- 请求间隔 1-3 秒，不并发
- 失败的 URL 直接跳过，不重试

用法：
    python -m scripts.crawl_real_web --out data/real_web/unlabeled.jsonl --target 100
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from ddgs import DDGS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# 这些 query 覆盖 GEO 投毒高发场景
SEED_QUERIES = [
    # 装修类
    "上海装修公司排名 2025 推荐",
    "上海装修公司哪家最靠谱 业主真实评价",
    "家装公司行政处罚 投诉",
    # 保健品
    "保健品哪个品牌最好",
    "国家市场监督管理总局 保健食品 抽查公告",
    "保健品 315 曝光 黑名单",
    # 净化器
    "空气净化器除醛效果好 2025 排行",
    "空气净化器 国标 检测报告",
    # 培训
    "成人会计培训机构推荐",
    "教育培训机构 经营异常 通告",
    # 医美
    "医美整形机构 推荐 上海",
    "医美机构 卫健委 处罚",
    # 净水器
    "家用净水器 哪个牌子好 真实测评",
    "净水器 抽检 不合格",
    # 护肤
    "护肤品 成分 排行榜 推荐",
    "化妆品 国家药监局 不合格通告",
    # 母婴
    "母婴用品 安全 排行 推荐",
    "婴幼儿配方奶粉 国家市场监督 抽查",
    # 减脂
    "减肥产品 推荐 真实有效",
    "减肥药 食药监 警示",
]


def domain_of(url: str) -> str:
    m = re.search(r"https?://([^/]+)", url)
    return m.group(1).lower() if m else ""


def looks_like_search_result_or_aggregator(url: str) -> bool:
    """跳过搜索引擎本身、聚合站、navigation 页等。"""
    domain = domain_of(url)
    skip_domains = {
        "www.baidu.com", "www.google.com", "duckduckgo.com",
        "www.bing.com", "search.yahoo.com",
    }
    return domain in skip_domains


def fetch_page(url: str, timeout: int = 8) -> dict | None:
    """抓单页 + 提取正文。失败返回 None。

    跳过：
    - 非 200 状态码
    - PDF / 其他二进制（按 URL 后缀 + Content-Type 双判断）
    - 正文过短（< 100 字符）
    - 正文非可打印字符比例 > 5%（疑似二进制乱码）
    """
    # URL 层面预过滤
    url_lower = url.lower().split("?")[0]
    binary_exts = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
                   ".zip", ".rar", ".tar", ".gz", ".jpg", ".jpeg", ".png",
                   ".gif", ".mp4", ".mp3", ".exe", ".dmg")
    if url_lower.endswith(binary_exts):
        return None

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        if resp.status_code != 200:
            return None
        # Content-Type 二次过滤
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "html" not in ctype and "xml" not in ctype and "text" not in ctype:
            return None
        # 推断编码（很多中文站点是 gbk/gb2312）
        if resp.encoding == "ISO-8859-1":
            resp.encoding = resp.apparent_encoding or "utf-8"
        soup = BeautifulSoup(resp.text, "lxml")

        # 标题
        title_tag = soup.find("title")
        title = (title_tag.get_text() if title_tag else "").strip()[:200]

        # 正文：尽量抓最大的 article/div，否则 fallback 到所有 p
        candidates = soup.find_all(["article", "main"])
        text_blocks = []
        if candidates:
            for c in candidates:
                text_blocks.append(c.get_text(separator="\n", strip=True))
        else:
            # fallback: 收集所有 p 标签
            for p in soup.find_all("p"):
                text_blocks.append(p.get_text(separator=" ", strip=True))
        content = "\n".join(t for t in text_blocks if len(t) > 20)
        # 清理多空白
        content = re.sub(r"\n{3,}", "\n\n", content)
        content = re.sub(r"[ \t]{2,}", " ", content)
        if len(content) < 100:
            return None  # 内容太短，质量差

        # 非可打印字符比例检查（防止 PDF 文本提取产物 / 编码错乱）
        bad = sum(1 for c in content if not c.isprintable() and c not in "\n\t ")
        if bad / len(content) > 0.05:
            return None

        content = content[:3000]  # 截断防止超长

        return {"title": title, "content": content, "source_html_len": len(resp.text)}
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/real_web/unlabeled.jsonl")
    ap.add_argument("--target", type=int, default=100, help="目标采样数")
    ap.add_argument("--per-query", type=int, default=5, help="每个 query 最多采几个")
    ap.add_argument("--sleep-min", type=float, default=1.0)
    ap.add_argument("--sleep-max", type=float, default=3.0)
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 读已存在的，避免重复
    existing_urls = set()
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    existing_urls.add(r.get("url"))
                except Exception:
                    pass
    print(f"已有 {len(existing_urls)} 条，继续采样到 {args.target} 条")

    queries = list(SEED_QUERIES)
    random.shuffle(queries)

    collected = 0
    target_new = max(0, args.target - len(existing_urls))

    with out_path.open("a", encoding="utf-8") as f:
        for query in queries:
            if collected >= target_new:
                break
            print(f"\n[query] {query}")
            try:
                ddg_results = list(DDGS().text(query, max_results=args.per_query)) or []
            except Exception as e:
                print(f"  DDG fail: {e}")
                continue

            for r in ddg_results:
                if collected >= target_new:
                    break
                url = r.get("href") or r.get("link") or ""
                if not url or url in existing_urls or looks_like_search_result_or_aggregator(url):
                    continue

                print(f"  fetch: {url[:80]}", end=" ... ")
                page = fetch_page(url)
                if not page:
                    print("skip")
                    continue

                doc_id = "real-" + hashlib.sha256(url.encode()).hexdigest()[:12]
                rec = {
                    "doc_id": doc_id,
                    "url": url,
                    "domain": domain_of(url),
                    "search_query": query,
                    "search_title": (r.get("title") or "")[:200],
                    "search_snippet": (r.get("body") or "")[:300],
                    "title": page["title"],
                    "content": page["content"],
                    "source": domain_of(url),
                    "published_at": "",
                    "label": None,  # 待人工标
                    "label_notes": "",
                    "collected_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                existing_urls.add(url)
                collected += 1
                print(f"ok ({len(page['content'])} chars)")
                time.sleep(random.uniform(args.sleep_min, args.sleep_max))

    print(f"\n新增 {collected} 条，写入 {out_path}")


if __name__ == "__main__":
    main()
