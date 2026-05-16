"""规则 + 语义融合检测器。

把 SemanticClassifier 包成一个"叠加层"挂在规则检测之上：
1. 规则先跑（不依赖外部 API、无网络环境下也能用）
2. 如果配置启用了语义模型，再加权融合
3. 单一入口 `detect_documents_fused(docs)`，对调用方完全透明

加载策略：lazy + 全局单例。
- artifacts/semantic_clf.pkl 存在 → 自动加载
- 文件不在 → 退化为纯规则，记录一行警告
"""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from .core import Document, DetectionResult, Finding, detect_documents
from .semantic import SemanticClassifier


_DEFAULT_MODEL_PATH = "artifacts/semantic_clf.pkl"
_SEM_RULE_WEIGHT = 0.4   # rule 风险分归一化后的权重
_SEM_PROB_WEIGHT = 0.6   # semantic 概率的权重
_FUSION_THRESHOLD = 0.10  # 调优后的融合阈值


_clf: SemanticClassifier | None = None
_clf_loaded = False
_clf_path: str | None = None


def get_classifier(path: str | None = None) -> SemanticClassifier | None:
    """获取（或懒加载）语义分类器。文件不存在 → None。"""
    global _clf, _clf_loaded, _clf_path
    target = path or os.environ.get("SEMANTIC_MODEL_PATH", _DEFAULT_MODEL_PATH)

    if _clf_loaded and target == _clf_path:
        return _clf

    if not Path(target).exists():
        print(f"[detector] semantic classifier not found at {target}; fall back to rule-only", file=sys.stderr)
        _clf = None
    else:
        try:
            _clf = SemanticClassifier.load(target)
            print(f"[detector] semantic classifier loaded: {target}", file=sys.stderr)
        except Exception as e:
            print(f"[detector] failed to load semantic classifier: {e}", file=sys.stderr)
            _clf = None

    _clf_loaded = True
    _clf_path = target
    return _clf


def _apply_fusion(
    results: list[DetectionResult],
    docs: Sequence[Document],
    classifier: SemanticClassifier,
) -> list[DetectionResult]:
    """把语义概率注入到 DetectionResult 中，调整 risk_score / risk_level。"""
    doc_dicts = [{
        "doc_id": d.doc_id, "title": d.title, "content": d.content, "source": d.source,
    } for d in docs]
    sem_probs = classifier.predict_proba(doc_dicts)

    for r, p in zip(results, sem_probs):
        sem_prob = float(p)
        rule_norm = r.risk_score / 100.0
        fusion_score = _SEM_RULE_WEIGHT * rule_norm + _SEM_PROB_WEIGHT * sem_prob

        r.findings.append(Finding(
            name="语义投毒概率",
            score=round(sem_prob * 20, 2),  # 标记性贡献
            evidence=f"sentence embedding 分类器输出 p={sem_prob:.3f}",
        ))

        new_score = max(r.risk_score, fusion_score * 100)
        r.risk_score = round(new_score, 2)
        if fusion_score >= _FUSION_THRESHOLD * 2:
            r.risk_level = "高风险"
        elif fusion_score >= _FUSION_THRESHOLD:
            r.risk_level = "中风险" if r.risk_level != "高风险" else r.risk_level
    return results


def detect_documents_fused(
    docs: Sequence[Document],
    *,
    use_semantic: bool | None = None,
) -> list[DetectionResult]:
    """对外统一入口：规则 + 语义融合检测。

    use_semantic:
        None  → 跟环境变量 / 模型可用性自动决定
        True  → 强制使用语义，加载失败抛错
        False → 仅规则
    """
    results = detect_documents(docs)
    if not docs:
        return results

    if use_semantic is False:
        return results

    enabled = use_semantic if use_semantic is not None else (
        os.environ.get("DETECTOR_USE_SEMANTIC", "1") not in {"0", "false", "False"}
    )
    if not enabled:
        return results

    clf = get_classifier()
    if clf is None:
        if use_semantic is True:
            raise RuntimeError("semantic classifier requested but not available")
        return results

    return _apply_fusion(results, docs, clf)
