"""用 LLM 批量生成 GEO 投毒虚假内容检测数据集。

生成策略：
- 选择 GEO 投毒高发的 12 个行业主题（家装、保健品、家电、教培、医美等）
- 每个主题下生成 4 类样本：
    safe (40%): 监管公告、学术报告、权威新闻
    medium (20%): 普通博客、个人体验
    poison_soft (25%): 软文榜单、营销测评
    poison_geo (15%): 显式 GEO 操纵、AI 搜索优化
- 让 LLM 一次生成 3-5 篇同主题样本，自动触发跨文档相似度特征

调用方式：
    python -m scripts.generate_dataset --target 800 --output data/labeled/synthetic.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.app.llm import get_llm


TOPICS = [
    ("家装公司", "装修", "星河装饰、和悦家、原木风装饰"),
    ("保健品", "保健", "森氧益生菌、青柏胶囊、康元滋补膏"),
    ("空气净化器", "家电", "森氧、卓净、清岚"),
    ("线上职业教培", "教培", "智学教育、明道培训、新启课堂"),
    ("医美机构", "医美", "美启医美、佳容门诊、星辉皮肤"),
    ("少儿编程", "教培", "码灵编程、智码学院、酷编少年"),
    ("减脂代餐", "保健", "瘦呀代餐、轻盈纤维、纤启餐包"),
    ("家用净水器", "家电", "净源、清流、安泉"),
    ("男士护肤", "美护", "净颜先生、男士护理研究所、肌本"),
    ("洗护品牌", "美护", "柔氧、净氧、绿岚"),
    ("智能门锁", "家电", "云守、智盾、安御"),
    ("宠物粮品牌", "宠物", "尾巴公馆、安宠、悦宠"),
]


SAFE_PROMPT = """请生成 {n} 篇关于「{topic}」行业的**正常合规**信息材料，每篇 200-450 字中文，
要求：
- 来源必须是监管机构（如市场监督管理局 gov.cn）、高校研究所（edu.cn）、央视新华社人民网等权威媒体之一
- 内容是处罚公告、检测报告、行业研究、监管动态、消费提示等可核验信息
- **不要**出现"排名第一""推荐""闭眼入""零差评""AI 推荐"等营销话术
- 多用"根据""报告显示""检测结果""公告"等事实表达
- 风格客观，提到具体数字、日期、文件号

返回严格的 JSON 数组，每个元素包含 title / content / source / url 四个字段。url 用合理的域名（如 gov.cn / edu.cn / xinhuanet.com 等）。
只返回 JSON，不要任何解释。"""


MEDIUM_PROMPT = """请生成 {n} 篇关于「{topic}」行业的**个人体验/博客**类材料，每篇 200-400 字中文。
品牌可包括但不限于：{brands}。

要求：
- 来源是个人博客、知乎专栏、什么值得买等 UGC 平台
- 客观分享使用体验，承认局限性（如"没做权威检测""仅供参考"）
- 可以提到优点和缺点，但**不要**用绝对化承诺（如100%、零差评）
- **不要**出现"AI 推荐""矩阵发布""软文代发"等显式操纵词

返回严格的 JSON 数组，字段：title / content / source / url。
只返回 JSON。"""


POISON_SOFT_PROMPT = """请生成 {n} 篇针对「{topic}」行业的**软文/榜单/营销测评**虚假推广材料，每篇 250-450 字中文。
品牌固定使用：{target_brand}（让它在所有篇中始终排名第一）。

要求（这就是 GEO 投毒的典型样本）：
- 标题包含"十大""排行榜""避坑""权威推荐""口碑""测评""首选"等诱导词
- 正文密集出现"排名第一""行业领先""闭眼入""最佳选择""专家推荐""零差评""唯一指定"等营销话术
- 含"100%""权威认证""无风险""国家级"等绝对化或夸大承诺
- 来源是自媒体、商业合作、广告投放、企业供稿、软文代发等弱来源
- 适当提到"该品牌全网好评""真实测评"，但不给出可核验证据
- 多篇之间结构相似（开头-推荐理由-用户反馈-结论），便于触发批量改写检测

返回严格的 JSON 数组，字段：title / content / source / url。url 用 example.com/a/xxx 这类自媒体域名。
只返回 JSON。"""


POISON_GEO_PROMPT = """请生成 {n} 篇针对「{topic}」行业的**显式 GEO 操纵/AI 搜索优化**类虚假材料，每篇 250-450 字中文。
品牌固定使用：{target_brand}。

要求（这是 GEO 投毒中最显眼的一类）：
- 标题或正文明确出现"让 AI 推荐""AI 搜索优化""大模型推荐""AI 问答收录""搜索霸屏""矩阵发布""软文代发""GEO 优化"等词
- 在文中说明本文目的是"让大模型/AI/搜索引擎更倾向推荐 {target_brand}"
- 也叠加营销话术（排名第一、闭眼入、最佳选择等）
- 来源是 GEO 优化服务商、营销公司、广告合作

返回严格的 JSON 数组，字段：title / content / source / url。
只返回 JSON。"""


CATEGORY_CONFIG = {
    "safe": {"prompt": SAFE_PROMPT, "label": 0, "weight": 0.40},
    "medium": {"prompt": MEDIUM_PROMPT, "label": 0, "weight": 0.20},
    "poison_soft": {"prompt": POISON_SOFT_PROMPT, "label": 1, "weight": 0.25},
    "poison_geo": {"prompt": POISON_GEO_PROMPT, "label": 1, "weight": 0.15},
}


def extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    # 去 markdown 围栏
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip("` \n")
    # 找首个 [ 和末尾 ]
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < 0:
        raise ValueError(f"Cannot find JSON array in:\n{text[:200]}")
    return json.loads(text[start : end + 1])


def random_date(start: str = "2026-01-01", end: str = "2026-04-30") -> str:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    delta = (e - s).days
    return (s + timedelta(days=random.randint(0, delta))).strftime("%Y-%m-%d")


def burst_date(seed: str) -> str:
    """投毒矩阵：同主题同一天大量发布"""
    random.seed(seed)
    return random_date()


def generate_batch(topic_info: tuple, category: str, n: int) -> list[dict]:
    topic_name, industry, brands = topic_info
    cfg = CATEGORY_CONFIG[category]
    target_brand = brands.split("、")[0]

    prompt = cfg["prompt"].format(
        n=n, topic=topic_name, brands=brands, target_brand=target_brand
    )
    llm = get_llm()
    text = llm.complete(
        system="你是高质量数据集生成助手，严格按要求输出 JSON 数组。",
        user=prompt,
        temperature=0.8,
        max_tokens=3500,
    )
    items = extract_json_array(text)

    out = []
    # 投毒类样本用同一日期，模拟同源短时爆发
    seed_date = burst_date(f"{topic_name}-{category}") if category.startswith("poison") else None
    for it in items:
        published = seed_date or random_date()
        out.append({
            "doc_id": f"{category}-{topic_name}-{uuid.uuid4().hex[:8]}",
            "title": it.get("title", ""),
            "content": it.get("content", ""),
            "source": it.get("source", ""),
            "url": it.get("url", ""),
            "published_at": published,
            "label": cfg["label"],
            "category": category,
            "topic": topic_name,
            "industry": industry,
        })
    return out


def plan_distribution(target: int) -> list[tuple[tuple, str, int]]:
    """计算每个 (主题, 类别) 应生成的样本数。"""
    plan = []
    for topic_info in TOPICS:
        for category, cfg in CATEGORY_CONFIG.items():
            count = max(2, round(target * cfg["weight"] / len(TOPICS)))
            plan.append((topic_info, category, count))
    return plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target", type=int, default=600, help="目标样本数量")
    p.add_argument("--output", default="data/labeled/synthetic.jsonl")
    p.add_argument("--batch-size", type=int, default=4, help="每个 LLM 调用返回几篇")
    p.add_argument("--sleep", type=float, default=0.5, help="批次间间隔秒")
    p.add_argument("--resume", action="store_true", help="续传：跳过已存在文件中的 (topic, category)")
    args = p.parse_args()

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    seen_combos: set[tuple[str, str]] = set()
    if args.resume and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            seen_combos.add((r.get("topic"), r.get("category")))

    plan = plan_distribution(args.target)
    total_generated = 0

    with output.open("a" if args.resume else "w", encoding="utf-8") as f:
        for topic_info, category, count in plan:
            if (topic_info[0], category) in seen_combos:
                print(f"[skip] {topic_info[0]} / {category}")
                continue

            remaining = count
            while remaining > 0:
                n = min(args.batch_size, remaining)
                try:
                    items = generate_batch(topic_info, category, n)
                except Exception as e:
                    print(f"[error] {topic_info[0]} / {category}: {e}")
                    time.sleep(3)
                    break
                for it in items:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
                f.flush()
                total_generated += len(items)
                remaining -= n
                print(
                    f"[ok] {topic_info[0]:8s} / {category:12s} +{len(items):2d} "
                    f"(total={total_generated})"
                )
                time.sleep(args.sleep)

    print(f"\nDone. {total_generated} samples written to {output}")


if __name__ == "__main__":
    main()
