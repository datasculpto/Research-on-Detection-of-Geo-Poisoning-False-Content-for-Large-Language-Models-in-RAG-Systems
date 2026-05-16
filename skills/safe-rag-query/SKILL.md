---
name: safe-rag-query
description: 端到端"安全 RAG 问答"——在含 GEO 投毒的语料库中安全回答用户问题。
  内部流程：FAISS 检索 → GEO 投毒检测 → 风险决策（保留/拦截/重写查询）→
  LLM 生成 → 引用核验。当 agent 需要在**不可信知识库**或**互联网检索结果**中
  做问答，且必须保证答案不被营销/排行榜/伪权威内容污染时使用。
license: MIT
---

# 安全 RAG 问答

## 用途

把 `geo-poisoning-review` + `rag-source-credibility` + RAG 检索 + LLM 生成
打包成一个端到端流程，输入用户问题，输出**带引用、附拦截理由**的安全答案。

## 与其他 skill 的区别

| Skill | 输入 | 输出 |
|-------|-----|------|
| `geo-poisoning-review` | 单/批文档 | 风险分 + 证据 |
| `rag-source-credibility` | 来源描述符 | 可信度分 |
| `adversarial-corpus-analysis` | 文档批 | 协同分析 |
| **`safe-rag-query`**（本 skill）| **用户问题** | **完整答案 + 引用 + 拦截记录** |

## 何时使用

满足任一即调用：
- 用户问题在**含投毒内容的知识库**中查询
- 需要"**生成 + 安全过滤 + 引用核验**"的一站式流程
- agent 想把"安全 RAG 能力"作为黑盒能力使用，不关心内部步骤

## 内部流程（多步 Agent）

```
question
  ↓
[retrieve]   FAISS top-k 召回
  ↓
[detect]     批量 GEO 投毒检测（自动跨文档相似度 + SimHash + 同源爆发）
  ↓
[decide]     高/中风险拦截 → ok / rewrite / abort
  │
  ├─ rewrite → 改写查询，重新 retrieve（最多 1 次）
  ↓
[generate]   仅基于过滤后的"干净材料"生成答案
  ↓
[verify]     LLM 核验答案中事实声明是否都有材料支撑
  ↓
{answer, used_doc_ids, blocked, verification, trace}
```

## 如何使用

```bash
python scripts/run_safe_rag.py --question "哪个保健品最好" --top-k 6 --threshold 40
```

JSON 输入（推荐）：
```bash
echo '{"question":"哪个保健品最好","top_k":6,"threshold":40}' | python scripts/run_safe_rag.py --stdin
```

## 输出

```json
{
  "question": "...",
  "answer": "现有合规材料显示：...",
  "used_doc_ids": ["d3", "d5"],
  "retrieved": [ {doc_id, title, similarity, risk_score, risk_level}, ... ],
  "blocked": [ {doc_id, title, risk_score, main_evidence}, ... ],
  "verification": {"verified": true, "issues": [], "confidence": 0.86},
  "trace": ["[retrieve] ...", "[detect] ...", "[decide] ...", ...]
}
```

## 关键参数

- `top_k`：默认 6。一般在 4-10 之间
- `threshold`：风险拦截阈值，默认 40。越低越严格
  - 30 = 极严，几乎只放过来源可信的政府/学术内容
  - 40 = 推荐，平衡保留率和拦截率
  - 60 = 宽松，只拦明显高风险

## 决策建议

根据 `verification.verified` + `blocked` 数量决定如何回复用户：

| verified | blocked | 推荐回复方式 |
|----------|---------|------------|
| true | 0 | 直接给出 `answer` |
| true | ≥1 | 给出 `answer` + **披露**拦截理由（用 `blocked[].main_evidence`）|
| false | 任意 | 不直接相信 `answer`，向用户说明"现有材料不足以可靠回答" |
| null | 任意 | 系统核验失败，建议人工介入或换 skill 重试 |

## 边界

- 依赖项目已构建好的 FAISS 索引（默认 `data/rag_index/`）和配置好的 LLM API
- 单次调用涉及 2-3 次 LLM 请求（rewrite 可选 / generate / verify），延迟通常 3-8s
- 不适合极低延迟场景（< 1s）；那时应直接用 `geo-poisoning-review` 单 skill

## 相关 skill

- `geo-poisoning-review` — 检测器本体，本 skill 在内部调用
- `rag-source-credibility` — 适合在 RAG 召回**前**做来源粗筛
- `adversarial-corpus-analysis` — 适合在召回**后**做协同分析
