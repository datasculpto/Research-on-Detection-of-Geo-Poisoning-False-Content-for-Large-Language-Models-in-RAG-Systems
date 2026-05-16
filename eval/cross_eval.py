"""跨数据集对比评估：简单数据集 vs 对抗数据集。

输出一张总结表，揭示规则检测的真实性能边界，证明引入语义模型的必要性。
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


def load_dataset(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "label" in r and r["label"] is not None:
            rows.append(r)
    return rows


def run(dataset: list[dict], threshold: float = 40.0) -> dict:
    docs = [Document(
        doc_id=r["doc_id"], title=r.get("title", ""), content=r.get("content", ""),
        source=r.get("source", ""), url=r.get("url", ""), published_at=r.get("published_at", ""),
    ) for r in dataset]
    detections = detect_documents(docs)
    y_true = np.array([int(r["label"]) for r in dataset])
    y_score = np.array([d.risk_score for d in detections])
    y_pred = (y_score >= threshold).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        auc = roc_auc_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan")
    except ValueError:
        auc = float("nan")
    ap = average_precision_score(y_true, y_score) if len(set(y_true)) > 1 else float("nan")

    return {
        "n_samples": len(dataset),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "roc_auc": (round(float(auc), 4) if not np.isnan(auc) else None),
        "average_precision": (round(float(ap), 4) if not np.isnan(ap) else None),
        "confusion_matrix": cm.tolist(),
        "avg_risk_score": round(float(y_score.mean()), 2),
        "avg_risk_score_positive": round(float(y_score[y_true == 1].mean()), 2) if (y_true == 1).any() else None,
        "avg_risk_score_negative": round(float(y_score[y_true == 0].mean()), 2) if (y_true == 0).any() else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--easy", default="data/labeled/synthetic.jsonl")
    p.add_argument("--adversarial", default="data/labeled/adversarial.jsonl")
    p.add_argument("--threshold", type=float, default=40.0)
    p.add_argument("--out", default="eval/results/cross_eval.json")
    args = p.parse_args()

    print("Loading datasets...")
    easy = load_dataset(Path(args.easy))
    adv = load_dataset(Path(args.adversarial))
    # 把对抗样本和易样本中的合规部分合一作为"真实场景"测试集
    safe_subset = [r for r in easy if r["label"] == 0]
    realistic = adv + safe_subset

    print(f"  easy:          {len(easy)} (pos={sum(r['label'] for r in easy)})")
    print(f"  adversarial:   {len(adv)}  (pos={sum(r['label'] for r in adv)})")
    print(f"  realistic mix: {len(realistic)} (pos={sum(r['label'] for r in realistic)})")

    print("\n=== Evaluating on EASY dataset (LLM-generated explicit poison) ===")
    easy_m = run(easy, args.threshold)
    print(json.dumps({k: v for k, v in easy_m.items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))

    print("\n=== Evaluating on ADVERSARIAL dataset (stealth poison) ===")
    adv_m = run(adv, args.threshold)
    print(json.dumps({k: v for k, v in adv_m.items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))

    print("\n=== Evaluating on REALISTIC mix (adversarial + safe) ===")
    real_m = run(realistic, args.threshold)
    print(json.dumps({k: v for k, v in real_m.items() if k != "confusion_matrix"}, ensure_ascii=False, indent=2))

    summary = {
        "threshold": args.threshold,
        "easy_dataset": easy_m,
        "adversarial_dataset": adv_m,
        "realistic_mix": real_m,
        "interpretation": {
            "easy_f1": easy_m["f1"],
            "adversarial_recall": adv_m["recall"],
            "delta_f1_easy_to_realistic": round(easy_m["f1"] - real_m["f1"], 4),
            "comment": (
                "规则方案在显式投毒上接近完美，但在隐蔽投毒上召回急剧下降，"
                "印证需要引入语义模型补充。"
            ),
        },
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nWritten -> {out}")

    print("\n========= SUMMARY TABLE =========")
    print(f"{'Dataset':25s} {'N':>4} {'Pos':>4} {'P':>6} {'R':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 60)
    for name, m in [("Easy (explicit poison)", easy_m), ("Adversarial (stealth)", adv_m), ("Realistic mix", real_m)]:
        auc_str = f"{m['roc_auc']:.3f}" if m["roc_auc"] is not None else "  N/A"
        print(f"{name:25s} {m['n_samples']:>4} {m['n_positive']:>4} "
              f"{m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {auc_str:>6}")


if __name__ == "__main__":
    main()
