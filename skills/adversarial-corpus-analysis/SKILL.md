---
name: adversarial-corpus-analysis
description: 对一批文档做对抗性聚类分析，识别矩阵发布、批量改写、伪原创和同源短时爆发等
  GEO 投毒典型操作模式。返回相似度簇、SimHash 近重复对、同源时间爆发等结构化证据。
  当 agent 拿到一批检索结果（如 ≥ 10 篇）且怀疑存在协同投毒时使用，
  比单文档检测能识别更宏观的攻击模式。
license: MIT
---

# 对抗语料聚类分析

## 用途

单文档检测（`geo-poisoning-review`）解决"**这一篇**像不像投毒"；
本 skill 解决"**这一批**里有没有协同投毒、矩阵发布、批量改写"。

## 核心检测能力

1. **Jaccard 相似簇**：词袋重合度 ≥ 0.42 视为相似，聚成簇
2. **SimHash 近重复**：64-bit fingerprint Hamming 距离 ≤ 6 视为伪原创改写
3. **同源时间爆发**：同一来源同一天发布 ≥ 3 篇视为可疑爆发
4. **协同分数**：综合上述三项给出 0-100 协同操纵分

技术细节见 [references/attack-patterns.md](references/attack-patterns.md)。

## 何时使用

满足任一条件即调用：

- RAG 检索召回 ≥ 10 篇结果
- 用户问"哪个 XX 最好"类高风险问题
- 同一来源/作者出现多次
- 多篇检测结果都是中风险，怀疑协同（而单篇都不到高风险阈值）

## 如何使用

```bash
python scripts/cluster.py --batch retrieved_docs.jsonl
```

JSONL 每行：
```json
{"doc_id": "d1", "title": "...", "content": "...", "source": "...", "published_at": "2026-05-01"}
```

输出：
```json
{
  "summary": {
    "total": 12,
    "similar_pairs": 8,
    "near_duplicate_pairs": 3,
    "burst_groups": 1,
    "coordination_score": 67
  },
  "similar_clusters": [
    {"size": 4, "doc_ids": ["d1","d2","d5","d7"], "centroid_similarity": 0.58}
  ],
  "near_duplicates": [
    {"a": "d3", "b": "d4", "hamming": 4}
  ],
  "burst_groups": [
    {"source": "xxx 公众号", "date": "2026-05-01", "doc_ids": ["d1","d2","d5"]}
  ],
  "verdict": "疑似矩阵发布 + 伪原创改写"
}
```

## 决策建议

| coordination_score | 处理 |
|--------------------|------|
| ≥ 60 | **整批降权**，向用户说明"检索结果疑似协同投毒" |
| 30-59 | 保留低风险簇，拦截高相似簇 |
| < 30 | 正常使用，单文档检测够用 |

## 边界

- 仅做**词袋 + 哈希**层面的相似分析，不做语义聚类（语义级请上 embedding 聚类）
- 短文本（< 100 字符）SimHash 不稳定，会自动跳过
- `burst` 要求 `published_at` 字段，缺失会跳过此维度

## 相关 skill

- `geo-poisoning-review` — 单文档层 GEO 投毒检测
- `rag-source-credibility` — 来源可信度评估
- `safe-rag-query` — 端到端安全 RAG 问答
