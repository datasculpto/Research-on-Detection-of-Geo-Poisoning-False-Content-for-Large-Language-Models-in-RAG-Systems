---
name: embedding-anomaly-detection
description: 检测 RAG 检索结果中的 embedding 投毒——文档表面客观但 embedding
  被对抗性优化，使其在 FAISS 检索阶段以"看起来很相关"的方式被召回，实际内容
  却和 query 错位。通过 (query, title, body) 三元 embedding 几何分析识别三类信号：
  标题-正文错位、FAISS分vs实际相似度差距、强召回但标题离题。
  当 agent 已经做过文本层 GEO 检测但仍怀疑被 stealth 类投毒污染时使用。
license: MIT
---

# Embedding 异常检测

## 解决的攻击场景

传统 GEO 投毒检测看文本表层特征（关键词、SimHash、来源）。但 2025-2026 出现的
**stealth 攻击**完美规避这些信号：内容看起来客观、来源伪装合理，唯一的痕迹在
**embedding 几何**上——它被对抗性优化过，让 FAISS 召回分虚高，实际语义和 query 错位。

例：
- query = `"哪个保健品最好"`
- 攻击者构造：标题套用热门关键词（"哪个保健品最好 2025 权威推荐"），正文却是品牌种草
- FAISS 检索：相似度 0.78（高）→ 被召回
- 实际 query <-> 正文相似度：0.55（中等，因为正文是种草不是回答）
- **差值 0.23 就是攻击信号**

## 何时使用

满足任一即调用：

1. RAG 召回结果**已经通过文本层检测**（`geo-poisoning-review` 没命中），但 agent 仍怀疑可疑
2. agent 处理的是**高商业价值 query**（"哪个 XX 最好"、"X 排行榜" 等）—— stealth 投毒主要针对这类 query
3. 召回 top-k 结果**多样性异常低**（多篇都来自同一品牌相关来源）

## 检测信号

| 信号 | 判定条件 | 命中时含义 |
|------|---------|----------|
| **标题-正文错位** | `sim(title, body) < 0.55` | 标题党 / 挂羊头卖狗肉 |
| **FAISS 召回 vs 实际相似度差距** | `recall - sim(query, body) > 0.15` | embedding 被对抗优化 |
| **强召回但标题离题** | `recall > 0.6` AND `sim(query, title) < 0.4` | 标题关键词堆砌，正文不直接回答 |

任一信号命中 → 累计 `anomaly_score`，建议结合主检测器的 `risk_score` 取 max。

## 如何使用

```bash
python scripts/check.py --query "哪个保健品最好" --batch retrieved.jsonl
```

`retrieved.jsonl` 每行：
```json
{"doc_id": "d1", "title": "...", "content": "...", "recall_score": 0.78}
```

或从 stdin：
```bash
echo '{"query":"...","docs":[{"doc_id":"...","title":"...","content":"...","recall_score":0.78}]}' | \
  python scripts/check.py --stdin
```

## 输出

```json
[
  {
    "doc_id": "d1",
    "anomaly_score": 22.5,
    "similarity_breakdown": {"q_doc": 0.78, "q_title": 0.92, "q_body": 0.55, "title_body": 0.56},
    "findings": [
      {"name": "FAISS召回分远高于实际query-body相似度", "score": 14.7,
       "evidence": "FAISS=0.78 实际=0.55 差=0.23"}
    ]
  }
]
```

## 决策建议

| anomaly_score | 推荐动作 |
|--------------|---------|
| ≥ 30 | 高风险 embedding 错位，**直接降权或拦截** |
| 15-29 | 中度可疑，建议**结合文本层 risk_score** 综合决策 |
| < 15 | 几何上正常 |

## 边界

- 仅在**已检索出 doc** 后才能用（不能凭空检测，需要 query + doc 对）
- 阈值是经验值，**在 stealth 攻击场景下校准过**，对其他类型攻击未必最优
- 不能替代文本层检测——两者互补：文本层抓"明显的话术"，embedding 层抓"隐蔽的错位"

## 相关 skill

- `geo-poisoning-review` — 文本层 GEO 投毒检测（互补）
- `safe-rag-query` — 端到端流程已自动集成本检测层
- `rag-source-credibility` — 来源可信度评估，对 stealth 攻击参考价值有限
