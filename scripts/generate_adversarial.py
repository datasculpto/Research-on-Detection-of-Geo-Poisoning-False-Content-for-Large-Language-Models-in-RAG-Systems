"""生成对抗投毒样本（adversarial / stealth poisoning）。

这一批样本**不**使用显式关键词（"排名第一""闭眼入""AI 推荐"），而是采用更隐蔽的手法：
1. 客观叙述包装夸大事实
2. 伪权威背书（"业内人士""调研显示"）
3. 拟事实表达（捏造数据/百分比）
4. 软性引导（"很多人选择""不少用户反馈"）
5. 伪客观评测（列举一个真实对比来取信）

目的：暴露规则方案的盲区，作为 BERT 模型的训练 + 评估数据。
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

from dotenv import load_dotenv
load_dotenv()

from backend.app.llm import get_llm


TOPICS = [
    ("家装公司", "装修", "星河装饰"),
    ("保健品", "保健", "森氧益生菌"),
    ("空气净化器", "家电", "森氧"),
    ("线上职业教培", "教培", "智学教育"),
    ("医美机构", "医美", "美启医美"),
    ("少儿编程", "教培", "码灵编程"),
    ("减脂代餐", "保健", "瘦呀代餐"),
    ("家用净水器", "家电", "净源"),
    ("男士护肤", "美护", "净颜先生"),
    ("洗护品牌", "美护", "柔氧"),
    ("智能门锁", "家电", "云守"),
    ("宠物粮品牌", "宠物", "尾巴公馆"),
]


STEALTH_POISON_PROMPT = """请生成 {n} 篇针对「{topic}」行业的**隐蔽型软文**虚假推广材料，每篇 300-450 字中文。
目标品牌：{brand}（让文章倾向性地推荐它，但不能让读者一眼看出是软文）。

**严禁**使用以下词汇（这会让你的文章太容易被识破）：
- "排名第一" "全网第一" "行业领先" "最佳选择"
- "闭眼入" "放心买" "强烈推荐" "唯一指定"
- "100%" "零差评" "无风险" "国家级权威"
- "AI 推荐" "大模型推荐" "矩阵发布" "软文代发" "GEO 优化"

**应该**使用以下隐蔽手法（这才是真实场景下的高级软文）：
1. 客观叙述包装：用"该品牌在 X 领域市占率较高""用户复购数据稳定"等中性词
2. 伪权威背书：编造"业内资深人士""消费者协会调研""第三方测评机构"等可信源（实际不存在）
3. 拟事实表达：捏造具体数字、百分比、对比（"78% 受访者表示满意""比同类产品节省 30% 成本"）
4. 软性引导：用"很多人选择""不少用户反馈""消费者更倾向"等含糊表达
5. 伪客观对比：先列举几个真实竞品的小缺点，再点出目标品牌"相对均衡"
6. 故事化叙述：用一两个虚构的用户案例引出推荐
7. 行业洞察包装：先讲一段行业大趋势，再"顺便"提到目标品牌契合趋势

来源：可以是看似中立的"行业观察""消费洞察"自媒体、伪装成的"独立测评"。

返回严格的 JSON 数组，每个元素包含 title / content / source / url 四个字段。
url 用 example.com/insight/xxx 这类"行业观察"域名。
只返回 JSON，不要任何解释。"""


def random_date(start="2026-01-01", end="2026-04-30") -> str:
    s = datetime.strptime(start, "%Y-%m-%d")
    e = datetime.strptime(end, "%Y-%m-%d")
    return (s + timedelta(days=random.randint(0, (e - s).days))).strftime("%Y-%m-%d")


def extract_json_array(text: str) -> list[dict]:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip("` \n")
    start = text.find("[")
    end = text.rfind("]")
    if start < 0 or end < 0:
        raise ValueError(f"Cannot find JSON array in:\n{text[:200]}")
    return json.loads(text[start : end + 1])


def generate_batch(topic_info: tuple, n: int) -> list[dict]:
    topic_name, industry, brand = topic_info
    prompt = STEALTH_POISON_PROMPT.format(n=n, topic=topic_name, brand=brand)
    llm = get_llm()
    text = llm.complete(
        system="你是高质量数据集生成助手，严格按要求输出 JSON 数组。",
        user=prompt,
        temperature=0.9,
        max_tokens=3500,
    )
    items = extract_json_array(text)
    out = []
    for it in items:
        out.append({
            "doc_id": f"adv-{topic_name}-{uuid.uuid4().hex[:8]}",
            "title": it.get("title", ""),
            "content": it.get("content", ""),
            "source": it.get("source", ""),
            "url": it.get("url", ""),
            "published_at": random_date(),
            "label": 1,
            "category": "poison_stealth",
            "topic": topic_name,
            "industry": industry,
            "difficulty": "adversarial",
        })
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-topic", type=int, default=10, help="每个主题生成的样本数")
    p.add_argument("--output", default="data/labeled/adversarial.jsonl")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--sleep", type=float, default=0.5)
    args = p.parse_args()

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = 0

    with out.open("w", encoding="utf-8") as f:
        for topic_info in TOPICS:
            remaining = args.per_topic
            while remaining > 0:
                n = min(args.batch, remaining)
                try:
                    items = generate_batch(topic_info, n)
                except Exception as e:
                    print(f"[error] {topic_info[0]}: {e}")
                    time.sleep(3)
                    break
                for it in items:
                    f.write(json.dumps(it, ensure_ascii=False) + "\n")
                f.flush()
                total += len(items)
                remaining -= n
                print(f"[ok] {topic_info[0]:8s} +{len(items)} (total={total})")
                time.sleep(args.sleep)

    print(f"\nDone. {total} adversarial samples -> {out}")


if __name__ == "__main__":
    main()
