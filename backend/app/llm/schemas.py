"""LLM 输出 schema。

用 pydantic 严格校验关键节点的 LLM 输出。
校验失败时，graph 会把错误回灌给 LLM 让它自行修正格式（最多 N 次），
仍然失败则降级返回 None / 空值，但整个 Agent 不崩。
"""
from __future__ import annotations

from pydantic import BaseModel, Field, ConfigDict


class VerifyOutput(BaseModel):
    """verify 节点的输出契约。"""

    model_config = ConfigDict(extra="ignore")

    verified: bool = Field(description="答案的事实声明能否在材料里找到依据")
    issues: list[str] = Field(default_factory=list, description="发现的问题列表")
    confidence: float = Field(ge=0.0, le=1.0, description="结论的置信度")


class RewriteOutput(BaseModel):
    """rewrite 节点（可选 schema 化）。轻量任务，目前 graph 仍按行返回，
    这里预留接口便于以后切换到 JSON 输出。"""

    model_config = ConfigDict(extra="ignore")

    query: str = Field(min_length=1, max_length=200)
    rationale: str = Field(default="", max_length=200)
