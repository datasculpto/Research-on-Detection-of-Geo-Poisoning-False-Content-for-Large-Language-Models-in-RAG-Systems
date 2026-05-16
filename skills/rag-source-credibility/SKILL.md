---
name: rag-source-credibility
description: 评估 RAG 检索来源的可信度。对 URL / domain / source 字符串
  做规则化打分，识别政府/学术/官方公告类高可信来源，识别自媒体/营销号/
  软文等低可信来源。返回 0-100 可信度分 + 标签 + 处理建议。
  当 agent 需要在不调用 LLM 的低成本前提下，对一组检索来源做快速分流时使用。
license: MIT
---

# 来源可信度评估

## 用途

GEO 投毒检测器（`geo-poisoning-review`）关注**内容**特征；
此 skill 关注**来源**特征，两者互补。

输入一个或一组来源描述符（URL / 域名 / 机构名 / `source` 字段），
返回 0-100 可信度分 + 命中的可信/弱信号 + 推荐处理动作。

## 何时使用

- 决定 RAG 检索结果是否进 LLM 上下文前，先做**来源粗筛**
- Agent 路由：高可信来源走直答，低可信来源走 GEO 投毒检测器深查
- 需要向用户披露**为什么相信/不相信**某条材料时

## 评分维度

| 维度 | 可信信号（加分） | 弱信号（减分） |
|------|---------------|--------------|
| 域名 | `gov.cn`/`edu.cn`/`doi.org`/`arxiv.org` | `mp.weixin`/`xhs`/匿名站 |
| 机构 | 央视/新华社/市场监督局/学报/信通院 | 自媒体/营销号/广告投放 |
| 内容标识 | 公告/判决/标准/检测报告 | 软文/推广/品牌合作 |

## 如何使用

### 单个来源

```bash
python scripts/score_source.py --url "https://scjgj.sh.gov.cn/xxx" --source "上海市市场监督管理局"
```

### 批量（推荐）

```bash
python scripts/score_source.py --batch sources.jsonl
```

### 从 stdin

```bash
echo '[{"url":"...","source":"..."}, ...]' | python scripts/score_source.py --stdin
```

## 输出

```json
{
  "credibility_score": 92,
  "credibility_level": "高可信",
  "trusted_signals": ["gov.cn", "市场监督"],
  "weak_signals": [],
  "recommendation": "直接使用，可作为权威引用"
}
```

## 决策建议

| 分数 | 等级 | 推荐动作 |
|------|------|---------|
| ≥ 70 | 高可信 | 直接使用 + 标注引用 |
| 40-69 | 中可信 | 进 RAG 但**强制做 geo-poisoning-review** |
| < 40 | 低可信 | 默认拦截，除非用户明确要求查询此类来源 |

## 边界

- 此 skill **只做规则匹配**，不调用 LLM、不联网验证域名是否真实存活
- 域名伪造（仿冒 gov.cn 子域）此 skill 检测不到，需要联网验证（不在本 skill 范围）
- 来源评估**不能替代内容评估**，两者要配合使用

## 相关 skill

- `geo-poisoning-review` — 内容层投毒检测，与本 skill 互补
- `adversarial-corpus-analysis` — 多文档对抗分析
