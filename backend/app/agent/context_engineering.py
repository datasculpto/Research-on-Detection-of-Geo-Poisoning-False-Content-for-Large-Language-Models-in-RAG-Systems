"""Context Engineering 工具：token 预算、优先级排序、压缩。

设计目标：
- 让 generate / verify 节点看到的不是"前 N 篇拼起来"，而是
    "在 token 预算内、按 final_risk 反向加权、最干净的优先"的精挑材料
- 给 verify 喂全文摘要 + 关键引文，不再只是 doc_id+title

不引入外部 tokenizer 依赖：用"中文 1.5 字符=1token、英文 4 字符=1token"
近似估算，对 DeepSeek/GPT 系列误差 ±15%，足够做预算控制。
"""
from __future__ import annotations

import re
from dataclasses import dataclass


# 不同节点对应的 token 预算（依据 DeepSeek-Chat 64k 上下文留余量）
GENERATE_CTX_BUDGET = 3500     # generate：留空间给 system + question + 答案
VERIFY_CTX_BUDGET = 2200       # verify：核验只需要核心证据，不要全文
PER_DOC_HARD_CAP = 800         # 单篇最多 800 token，防止一篇长文档独占预算


_CJK_RE = re.compile(r"[一-鿿　-〿＀-￯]")


def count_tokens(text: str) -> int:
    """估算 token 数。中文字符 1 个 ≈ 1.5 token，其他字符 4 个 ≈ 1 token。

    误差约 ±15%，足以做预算控制。生产环境应换 tiktoken。
    """
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    return int(cjk * 1.5 + other / 4)


def truncate_to_tokens(text: str, max_tokens: int) -> str:
    """按 token 预算截断文本，尽量保留完整句子。"""
    if not text:
        return ""
    if count_tokens(text) <= max_tokens:
        return text

    # 二分查找最佳截断点
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1

    truncated = text[:lo]
    # 尽量在句号/换行处收尾，避免半句
    for sep in ["。", "\n", "；", ".", ";"]:
        idx = truncated.rfind(sep)
        if idx > len(truncated) * 0.7:
            return truncated[: idx + 1] + " …"
    return truncated + " …"


def sort_by_priority(filtered: list[dict]) -> list[dict]:
    """检索材料按 (final_risk 升序, similarity 降序) 排序。

    最干净 + 最相关的材料排在前面，
    LLM 注意力机制对开头更敏感，能减少被中后段噪声带偏。
    """
    def _key(r: dict) -> tuple[float, float]:
        # final_risk 越低越优先（升序）；similarity 越高越优先（降序）
        final_risk = float(r.get("final_risk") or r.get("risk_score") or 0.0)
        sim = float(r.get("similarity") or 0.0)
        return (final_risk, -sim)
    return sorted(filtered, key=_key)


def build_token_budgeted_context(
    filtered: list[dict],
    *,
    budget: int = GENERATE_CTX_BUDGET,
    per_doc_cap: int = PER_DOC_HARD_CAP,
) -> tuple[str, list[str], dict]:
    """在 token 预算内拼上下文。

    返回 (context_str, used_doc_ids, stats)
    stats = {"used": N, "skipped": M, "tokens_used": T, "tokens_budget": B}
    """
    sorted_docs = sort_by_priority(filtered)
    parts: list[str] = []
    used_ids: list[str] = []
    used_tokens = 0
    skipped = 0

    for r in sorted_docs:
        content = (r.get("content") or "")
        truncated = truncate_to_tokens(content, per_doc_cap)
        block = (
            f"[{r['doc_id']}] 标题：{r.get('title', '')}\n"
            f"来源：{r.get('source', '')} "
            f"(风险分: {int(r.get('risk_score') or 0)})\n"
            f"内容：{truncated}"
        )
        block_tokens = count_tokens(block)
        if used_tokens + block_tokens > budget:
            skipped += 1
            continue
        parts.append(block)
        used_ids.append(r["doc_id"])
        used_tokens += block_tokens

    return "\n\n---\n\n".join(parts), used_ids, {
        "used": len(used_ids),
        "skipped": skipped,
        "tokens_used": used_tokens,
        "tokens_budget": budget,
    }


def extract_key_quotes(content: str, max_quotes: int = 2, max_each: int = 80) -> list[str]:
    """从正文里抽 1-2 句最像"事实陈述"的关键引文，供 verify 使用。

    启发式：含数字/百分比/编号/年份的句子优先（事实密度高）。
    """
    if not content:
        return []
    sentences = re.split(r"[。！？\n]", content)
    fact_pat = re.compile(r"\d+(?:[.,]\d+)?[%‰元万年月日]|2\d{3}|[A-Z]+\d+|公告|判决|抽查|检测")

    scored: list[tuple[int, str]] = []
    for s in sentences:
        s = s.strip()
        if 8 <= len(s) <= 200:
            score = len(fact_pat.findall(s))
            if score > 0:
                scored.append((score, s))

    scored.sort(key=lambda x: -x[0])
    quotes = []
    for _, s in scored[:max_quotes]:
        if len(s) > max_each:
            s = s[:max_each] + "…"
        quotes.append(s)
    return quotes


def build_verify_brief(
    used_materials: list[dict],
    *,
    budget: int = VERIFY_CTX_BUDGET,
    summary_chars: int = 150,
) -> tuple[list[dict], dict]:
    """把"喂给 verify 的材料"从 doc_id+title 扩展为"摘要 + 关键引文"。

    每条材料压成：
        {
            "doc_id": ...,
            "title": ...,
            "source": ...,
            "risk_score": ...,
            "summary": 150 字内的正文摘要,
            "key_quotes": [1-2 句关键引文]
        }
    """
    brief: list[dict] = []
    used_tokens = 0
    for r in sort_by_priority(used_materials):
        content = (r.get("content") or "")
        summary = truncate_to_tokens(content[:600], summary_chars * 2)
        quotes = extract_key_quotes(content)

        item = {
            "doc_id": r["doc_id"],
            "title": r.get("title", ""),
            "source": r.get("source", ""),
            "risk_score": r.get("risk_score") or 0,
            "summary": summary,
            "key_quotes": quotes,
        }
        item_tokens = count_tokens(str(item))
        if used_tokens + item_tokens > budget:
            break
        brief.append(item)
        used_tokens += item_tokens

    return brief, {
        "used": len(brief),
        "total": len(used_materials),
        "tokens_used": used_tokens,
        "tokens_budget": budget,
    }
