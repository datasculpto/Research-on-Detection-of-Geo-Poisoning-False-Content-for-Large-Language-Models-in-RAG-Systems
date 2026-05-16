"""训练 SemanticClassifier 并对比规则方案 vs 语义方案 vs 融合方案。

数据切分策略（严格防作弊）：
- 训练集：easy 数据集的 80%（既有 safe 也有 poison_soft/geo）
- 验证集：easy 数据集的 20% + 全部 adversarial 数据集
- 关键：adversarial 数据集**全部留在验证集**，模型从未见过它的隐蔽手法
- 这模拟"训练时只能用已知投毒手段，部署后会遇到新型隐蔽投毒"的真实场景

输出：
- artifacts/semantic_clf.pkl  训练好的模型
- eval/results/baselines.json 三种方法的对比指标
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv
load_dotenv()

import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, average_precision_score,
)

from backend.app.detector import Document, detect_documents
from backend.app.detector.semantic import SemanticClassifier


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "label" in r and r["label"] is not None:
            rows.append(r)
    return rows


def rule_scores(docs: list[dict]) -> np.ndarray:
    documents = [Document(
        doc_id=d["doc_id"], title=d.get("title", ""), content=d.get("content", ""),
        source=d.get("source", ""), url=d.get("url", ""), published_at=d.get("published_at", ""),
    ) for d in docs]
    detections = detect_documents(documents)
    return np.array([d.risk_score for d in detections])


def metrics(y_true, y_pred, y_score=None, label="") -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out = {
        "label": label,
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
    }
    if y_score is not None and len(set(y_true)) > 1:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        out["average_precision"] = round(float(average_precision_score(y_true, y_score)), 4)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--easy", default="data/labeled/synthetic.jsonl")
    p.add_argument("--adversarial", default="data/labeled/adversarial.jsonl")
    p.add_argument("--model-out", default="artifacts/semantic_clf.pkl")
    p.add_argument("--metrics-out", default="eval/results/baselines.json")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--rule-threshold", type=float, default=40.0)
    p.add_argument("--sem-threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    easy = load_jsonl(Path(args.easy))
    adv = load_jsonl(Path(args.adversarial))

    # 切分 easy 为 train/test
    easy = list(easy)
    rng.shuffle(easy)
    cut = int(len(easy) * args.train_ratio)
    train_easy = easy[:cut]
    test_easy = easy[cut:]
    test_realistic = test_easy + adv

    print(f"train_easy:      {len(train_easy)}  (pos={sum(r['label'] for r in train_easy)})")
    print(f"test_easy:       {len(test_easy)}   (pos={sum(r['label'] for r in test_easy)})")
    print(f"test_adversarial:{len(adv)}  (pos={sum(r['label'] for r in adv)})")
    print(f"test_realistic:  {len(test_realistic)} (pos={sum(r['label'] for r in test_realistic)})")

    # 训练语义分类器
    print("\n[1/3] Training SemanticClassifier...")
    clf = SemanticClassifier()
    train_labels = [r["label"] for r in train_easy]
    train_info = clf.fit(train_easy, train_labels)
    print(f"  -> {train_info}")
    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    clf.save(args.model_out)
    print(f"  -> saved {args.model_out}")

    all_results = {}
    for name, test_set in [("test_easy", test_easy), ("test_adversarial", adv), ("test_realistic", test_realistic)]:
        if not test_set:
            continue
        print(f"\n[eval] {name} (n={len(test_set)})")
        y_true = np.array([r["label"] for r in test_set])

        # --- 规则方案 ---
        rs = rule_scores(test_set)
        rule_pred = (rs >= args.rule_threshold).astype(int)
        m_rule = metrics(y_true, rule_pred, rs, label="rule_only")

        # --- 语义方案 ---
        sem_probs = clf.predict_proba(test_set)
        sem_pred = (sem_probs >= args.sem_threshold).astype(int)
        m_sem = metrics(y_true, sem_pred, sem_probs, label="semantic_only")

        # --- 融合方案（取 max 投票）---
        fusion_score = np.maximum(rs / 100.0, sem_probs)
        fusion_pred = ((rs >= args.rule_threshold) | (sem_probs >= args.sem_threshold)).astype(int)
        m_fusion = metrics(y_true, fusion_pred, fusion_score, label="fusion")

        all_results[name] = {
            "n_samples": len(test_set),
            "n_positive": int(y_true.sum()),
            "rule_only": m_rule,
            "semantic_only": m_sem,
            "fusion": m_fusion,
        }
        for m in (m_rule, m_sem, m_fusion):
            auc = m.get("roc_auc")
            auc_s = f"{auc:.3f}" if auc is not None else " N/A"
            print(f"  {m['label']:14s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} AUC={auc_s}")

    summary = {
        "config": {
            "rule_threshold": args.rule_threshold,
            "semantic_threshold": args.sem_threshold,
            "train_size": len(train_easy),
            "embedding_provider": clf.embeddings._provider,
            "embedding_model": clf.embeddings.model_name,
        },
        "training": train_info,
        "evaluations": all_results,
    }

    out_path = Path(args.metrics_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten -> {out_path}")

    print("\n=========== FINAL TABLE ===========")
    print(f"{'Dataset':20s} {'Method':14s} {'P':>6} {'R':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 64)
    for name, res in all_results.items():
        for method in ["rule_only", "semantic_only", "fusion"]:
            m = res[method]
            auc = m.get("roc_auc")
            auc_s = f"{auc:.3f}" if auc is not None else " N/A"
            print(f"{name:20s} {method:14s} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {auc_s:>6}")
        print()


if __name__ == "__main__":
    main()
