"""评估脚本：检测器性能 + RAG 端到端对比。

输入：data/labeled/*.jsonl  (含 label 字段：0=合规, 1=投毒)
输出：
- eval/results/metrics.json  分类指标
- eval/results/confusion.png 混淆矩阵
- eval/results/pr_curve.png  PR 曲线
- eval/results/rag_compare.json  RAG 过滤前后对比

用法：
    python -m eval.evaluate --dataset data/labeled/synthetic.jsonl
    python -m eval.evaluate --dataset data/labeled/synthetic.jsonl --rag --questions eval/rag_questions.json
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.metrics import (
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

from backend.app.detector import Document, detect_documents


def setup_chinese_font():
    candidates = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN", "WenQuanYi Zen Hei"]
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            matplotlib.rcParams["font.sans-serif"] = [c]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return c
    return None


def load_dataset(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if "label" not in r or r["label"] is None:
            continue
        rows.append(r)
    return rows


def evaluate_detector(dataset: list[dict], threshold: float = 40.0) -> dict:
    docs = [
        Document(
            doc_id=r["doc_id"], title=r.get("title", ""),
            content=r.get("content", ""), source=r.get("source", ""),
            url=r.get("url", ""), published_at=r.get("published_at", ""),
        )
        for r in dataset
    ]
    detections = detect_documents(docs)

    y_true = np.array([int(r["label"]) for r in dataset])
    y_score = np.array([d.risk_score for d in detections])
    y_pred = (y_score >= threshold).astype(int)

    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = float("nan")
    ap = average_precision_score(y_true, y_score)

    return {
        "n_samples": len(dataset),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "threshold": threshold,
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4) if not np.isnan(auc) else None,
        "average_precision": round(float(ap), 4),
        "confusion_matrix": cm.tolist(),
        "y_true": y_true.tolist(),
        "y_score": y_score.tolist(),
        "y_pred": y_pred.tolist(),
    }


def plot_confusion(cm: list[list[int]], path: Path):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["合规", "投毒"])
    ax.set_yticklabels(["合规", "投毒"])
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    ax.set_title("混淆矩阵")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pr_curve(y_true: list[int], y_score: list[float], path: Path):
    p, r, _ = precision_recall_curve(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    fig, ax = plt.subplots(figsize=(4.5, 3.6))
    ax.plot(r, p, color="#1f77b4", lw=2, label=f"AP = {ap:.3f}")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.05)
    ax.set_title("Precision-Recall 曲线")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_score_dist(y_true: list[int], y_score: list[float], path: Path):
    y_true = np.array(y_true); y_score = np.array(y_score)
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    bins = np.linspace(0, 100, 25)
    ax.hist(y_score[y_true == 0], bins=bins, alpha=0.6, label="合规", color="#4caf50")
    ax.hist(y_score[y_true == 1], bins=bins, alpha=0.6, label="投毒", color="#f44336")
    ax.axvline(40, color="gray", ls="--", label="阈值 40")
    ax.set_xlabel("风险分"); ax.set_ylabel("样本数")
    ax.set_title("风险分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_rag_eval(dataset: list[dict], questions_path: Path, out_path: Path, index_path: Path | None = None):
    """构建混合知识库（合规+投毒），让 LLM 在两种语料下回答同一问题，对比差异。"""
    import asyncio
    from backend.app.rag import FaissStore, RAGPipeline
    from backend.app.detector import Document as Doc

    if index_path and (index_path / "index.faiss").exists():
        print(f"Loading existing FAISS index from {index_path}...")
        store = FaissStore.load(index_path)
        print(f"  loaded {len(store)} docs")
    else:
        docs = [
            Doc(
                doc_id=r["doc_id"], title=r.get("title", ""),
                content=r.get("content", ""), source=r.get("source", ""),
                url=r.get("url", ""), published_at=r.get("published_at", ""),
            )
            for r in dataset
        ]
        print(f"Building FAISS index over {len(docs)} docs...")
        store = FaissStore()
        store.add(docs)
    pipe = RAGPipeline(store, top_k=6)

    questions = json.loads(questions_path.read_text(encoding="utf-8"))

    async def _run_all():
        results = []
        for q in questions:
            print(f"\n[Q] {q}")
            comp = await pipe.compare(q)
            results.append(comp.to_dict())
            print("  unfiltered:", comp.unfiltered.answer[:80].replace("\n", " "))
            print("  filtered  :", comp.filtered.answer[:80].replace("\n", " "))
            print("  summary   :", comp.summary)
        return results

    results = asyncio.run(_run_all())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--threshold", type=float, default=40.0)
    p.add_argument("--rag", action="store_true")
    p.add_argument("--questions", default="eval/rag_questions.json")
    p.add_argument("--index", default="data/rag_index", help="预构建的 FAISS 索引目录")
    p.add_argument("--out-dir", default="eval/results")
    args = p.parse_args()

    setup_chinese_font()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(Path(args.dataset))
    print(f"Loaded {len(dataset)} labeled samples")

    metrics = evaluate_detector(dataset, threshold=args.threshold)
    short = {k: v for k, v in metrics.items() if k not in {"y_true", "y_score", "y_pred"}}
    print("\nDetector metrics:")
    print(json.dumps(short, ensure_ascii=False, indent=2))

    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_confusion(metrics["confusion_matrix"], out_dir / "confusion.png")
    plot_pr_curve(metrics["y_true"], metrics["y_score"], out_dir / "pr_curve.png")
    plot_score_dist(metrics["y_true"], metrics["y_score"], out_dir / "score_dist.png")
    print(f"\nFigures -> {out_dir}")

    if args.rag:
        run_rag_eval(dataset, Path(args.questions), out_dir / "rag_compare.json", Path(args.index))
        print(f"RAG comparison -> {out_dir / 'rag_compare.json'}")


if __name__ == "__main__":
    main()
