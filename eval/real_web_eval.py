"""在人工标注的真实网页测试集上跑检测器评估。

对比维度：
- 自构造数据集（synthetic+adversarial, n=704）
- 真实网页人工标注集（real_web/unlabeled.jsonl 中 label != null 的部分）

如果检测器在自构造上 F1 高但在真实网页上 F1 低 → 暴露过拟合。
这个对比是项目最有说服力的"诚实指标"。

用法：
    python -m eval.real_web_eval
    python -m eval.real_web_eval --file data/real_web/unlabeled.jsonl --threshold 40
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

import numpy as np
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)

from backend.app.detector import Document, detect_documents


def load_labeled(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("label") in (0, 1):
            rows.append(r)
    return rows


def to_docs(rows: list[dict]) -> list[Document]:
    return [
        Document(
            doc_id=r["doc_id"],
            title=r.get("title", ""),
            content=r.get("content", ""),
            source=r.get("source", ""),
            url=r.get("url", ""),
            published_at=r.get("published_at", ""),
        )
        for r in rows
    ]


def evaluate(rows: list[dict], threshold: float = 40.0) -> dict:
    if not rows:
        return {"n_samples": 0, "msg": "empty test set"}

    docs = to_docs(rows)
    results = detect_documents(docs)

    y_true = np.array([int(r["label"]) for r in rows])
    y_score = np.array([d.risk_score for d in results])
    y_pred = (y_score >= threshold).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        auc = roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else None
    except ValueError:
        auc = None
    try:
        ap = average_precision_score(y_true, y_score) if len(set(y_true)) > 1 else None
    except ValueError:
        ap = None

    # 把每条样本的预测结果也写出（便于诊断）
    per_sample = []
    for row, det, score, pred in zip(rows, results, y_score, y_pred):
        per_sample.append({
            "doc_id": row["doc_id"],
            "url": row.get("url", ""),
            "source": row.get("source", ""),
            "title": row.get("title", "")[:80],
            "label": row["label"],
            "predicted": int(pred),
            "risk_score": float(score),
            "correct": int(pred == row["label"]),
            "findings": [f.name for f in det.findings],
        })

    return {
        "n_samples": len(rows),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "threshold": threshold,
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4) if auc is not None else None,
        "average_precision": round(float(ap), 4) if ap is not None else None,
        "confusion_matrix": cm.tolist(),
        "per_sample": per_sample,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/real_web/unlabeled.jsonl")
    ap.add_argument("--threshold", type=float, default=40.0)
    ap.add_argument("--out-dir", default="eval/results")
    args = ap.parse_args()

    path = Path(args.file)
    rows = load_labeled(path)

    if not rows:
        print(f"[warn] no labeled samples in {path}")
        print("先跑：python -m scripts.crawl_real_web --target 100")
        print("再跑：python -m scripts.label_real_web")
        return

    print(f"加载 {len(rows)} 条已标注真实网页样本")
    print(f"  正样本: {sum(1 for r in rows if r['label'] == 1)}")
    print(f"  负样本: {sum(1 for r in rows if r['label'] == 0)}")

    metrics = evaluate(rows, threshold=args.threshold)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "real_web_metrics.json"
    out_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 控制台打印
    print(f"\n=== 真实网页测试集指标（threshold={args.threshold}）===")
    summary_keys = ["n_samples", "n_positive", "n_negative",
                    "precision", "recall", "f1", "roc_auc", "average_precision"]
    for k in summary_keys:
        print(f"  {k}: {metrics.get(k)}")
    print(f"  confusion_matrix: {metrics['confusion_matrix']}")
    print(f"\n报告：{out_path}")


if __name__ == "__main__":
    main()
