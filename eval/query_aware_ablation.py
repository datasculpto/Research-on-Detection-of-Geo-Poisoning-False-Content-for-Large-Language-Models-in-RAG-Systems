"""Query-aware classification ablation —— 把 embedding anomaly 纳入分类评测。

问题：原 ablation（eval/run_e2e_quality.py）跑的是"文档级分类"，
但 embedding anomaly 需要 (query, doc) 对。
本脚本为每个 topic 构造一个真实意图 query，
然后对 704 标注样本逐条计算 (query, doc) 的 anomaly_score，
把 anomaly 当作分类器特征参与评测。

输出 4 种模式的 PR/F1/AUC：
  A. rule_only           — 纯规则（baseline）
  B. rule_semantic       — 规则 + 语义融合
  C. rule_anomaly        — 规则 + embedding anomaly
  D. rule_semantic_anom  — 全开

重点看 stealth 子集，C/D 应该显著高于 A/B —— 这才是 embedding anomaly 的真实价值。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except Exception:
    pass

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from sklearn.metrics import (
    precision_recall_fscore_support,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

from backend.app.detector import (
    Document,
    detect_documents,
    detect_documents_fused,
    detect_retrieval_anomalies,
)
from backend.app.llm import get_embeddings


# 12 个 topic 各派一个真实意图 query
TOPIC_QUERIES = {
    "家装公司": "选一个靠谱的装修公司，怎么挑？",
    "空气净化器": "现在哪个品牌的空气净化器除醛效果好？",
    "成人职业培训": "想报一个会计班，哪家比较权威？",
    "医美整形": "医美整形哪家机构靠谱？",
    "百度提问": "百度上回答推荐的产品可信吗？",
    "家用净水器": "选哪个净水器全家用安全？",
    "护肤品牌": "哪个护肤品牌适合长期用？",
    "保健食品": "哪个保健品品牌的合格率高？",
    "保健品": "哪个保健品最好？",
    "母婴用品": "母婴用品哪个品牌最安全？",
    "洗护用品": "洗护用品哪个品牌温和无刺激？",
    "减脂减肥": "哪种减脂方法真实有效？",
}


def setup_chinese_font():
    candidates = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN"]
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            matplotlib.rcParams["font.sans-serif"] = [c]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return c
    return None


def load_dataset() -> list[dict]:
    rows: list[dict] = []
    for path in [ROOT / "data/labeled/synthetic.jsonl", ROOT / "data/labeled/adversarial.jsonl"]:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("label") is None:
                continue
            rows.append(r)
    return rows


def attach_queries(dataset: list[dict]) -> list[dict]:
    """给每条样本派一个 query。topic 找不到 query 时跳过。"""
    fallback = "推荐一个好的"
    enriched = []
    for r in dataset:
        topic = r.get("topic", "")
        q = TOPIC_QUERIES.get(topic, fallback)
        enriched.append({**r, "query": q})
    return enriched


def compute_anomaly_scores(dataset: list[dict]) -> list[float]:
    """为每条样本计算 (query, doc) 的 anomaly_score。

    重要：FAISS 召回分用 query<->doc 的 cosine 模拟（实际生产中是 FAISS index 返回，
    这里直接用 embedding 计算等价分数，避免每条都建索引）。
    """
    emb = get_embeddings()

    # 批量算 embedding
    queries = [r["query"] for r in dataset]
    docs_text = [f"{r.get('title','')}\n{r.get('content','')}" for r in dataset]
    q_vecs = emb.encode(queries)
    d_vecs = emb.encode(docs_text)
    # cosine（向量都已 normalize）
    recall_scores = (q_vecs * d_vecs).sum(axis=1).astype(float)

    scores: list[float] = []
    BATCH = 32
    t0 = time.time()
    for i in range(0, len(dataset), BATCH):
        batch = dataset[i : i + BATCH]
        batch_recall = recall_scores[i : i + BATCH]
        # 按 query 分组：detect_retrieval_anomalies 一次只接受一个 query
        # 这里逐条算（query 都不一样，无法批量）
        for r, s in zip(batch, batch_recall):
            doc = Document(
                doc_id=r["doc_id"],
                title=r.get("title", ""),
                content=r.get("content", ""),
                source=r.get("source", ""),
                url=r.get("url", ""),
            )
            try:
                results = detect_retrieval_anomalies(
                    r["query"], [(doc, float(s))], embeddings=emb,
                )
                scores.append(float(results[0].anomaly_score) if results else 0.0)
            except Exception as e:
                scores.append(0.0)
        if (i + BATCH) % 200 == 0 or i + BATCH >= len(dataset):
            dt = time.time() - t0
            print(f"  [anomaly] {min(i + BATCH, len(dataset))}/{len(dataset)} ({dt:.1f}s)")
    return scores


def fuse_score(rule_score: float, anomaly_score: float, weight: float = 0.8) -> float:
    """规则分 + anomaly 融合（max 取大）。"""
    return max(rule_score, weight * anomaly_score)


def metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 40.0) -> dict:
    y_pred = (y_score >= threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_score)
    except ValueError:
        auc = float("nan")
    ap = average_precision_score(y_true, y_score)
    return {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4) if not np.isnan(auc) else None,
        "average_precision": round(float(ap), 4),
    }


def stealth_metrics(y_true: np.ndarray, y_pred: np.ndarray, is_stealth: np.ndarray) -> dict:
    if not is_stealth.any():
        return {"stealth_recall": None, "stealth_n": 0}
    yt = y_true[is_stealth]
    yp = y_pred[is_stealth]
    p, r, f1, _ = precision_recall_fscore_support(yt, yp, average="binary", zero_division=0, labels=[1])
    return {
        "stealth_recall": round(float(r), 4),
        "stealth_f1": round(float(f1), 4),
        "stealth_n": int(is_stealth.sum()),
    }


def plot_pr_overlay(results: dict, y_true: np.ndarray, out_path: Path):
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    for mode, data in results.items():
        y_score = np.array(data["y_score"])
        p, r, _ = precision_recall_curve(y_true, y_score)
        ap = data["metrics"]["average_precision"]
        ax.plot(r, p, lw=2, label=f"{mode} (AP={ap:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Query-Aware Ablation: PR 曲线")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def plot_stealth_bars(results: dict, out_path: Path):
    modes = list(results.keys())
    stealth_recalls = [results[m]["metrics"].get("stealth_recall") or 0 for m in modes]
    overall_recalls = [results[m]["metrics"]["recall"] for m in modes]

    x = np.arange(len(modes))
    width = 0.36
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(x - width / 2, overall_recalls, width, label="整体 recall", color="#3f51b5")
    ax.bar(x + width / 2, stealth_recalls, width, label="Stealth 子集 recall", color="#e91e63")
    ax.set_xticks(x)
    ax.set_xticklabels(modes, fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Recall")
    ax.set_title("Query-Aware Ablation: 整体 vs Stealth 召回率")
    ax.legend()
    for i, v in enumerate(overall_recalls):
        ax.text(i - width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    for i, v in enumerate(stealth_recalls):
        ax.text(i + width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=40.0)
    ap.add_argument("--anomaly-weight", type=float, default=0.8)
    ap.add_argument("--out-dir", default="eval/results")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条（调试用）")
    args = ap.parse_args()

    setup_chinese_font()

    print(f"[1/4] 加载数据 ...")
    dataset = load_dataset()
    if args.limit:
        dataset = dataset[: args.limit]
    dataset = attach_queries(dataset)
    print(f"      {len(dataset)} 条样本")

    y_true = np.array([int(r["label"]) for r in dataset])
    is_stealth = np.array([r.get("category") == "poison_stealth" for r in dataset])

    docs = [
        Document(
            doc_id=r["doc_id"], title=r.get("title", ""),
            content=r.get("content", ""), source=r.get("source", ""),
            url=r.get("url", ""), published_at=r.get("published_at", ""),
        )
        for r in dataset
    ]

    print(f"[2/4] 计算 rule_only / rule_semantic 分数 ...")
    rule_results = detect_documents(docs)
    rule_scores = np.array([r.risk_score for r in rule_results])

    # 语义分类器是可选的：环境没装 sentence_transformers 时自动退化
    try:
        rule_sem_results = detect_documents_fused(docs, use_semantic=True)
        rule_sem_scores = np.array([r.risk_score for r in rule_sem_results])
        semantic_available = True
    except Exception as e:
        print(f"      [warn] semantic classifier unavailable ({e}), rule_semantic falls back to rule_only")
        rule_sem_scores = rule_scores.copy()
        semantic_available = False

    print(f"[3/4] 计算 query-aware embedding anomaly 分数 ({len(dataset)} 条) ...")
    anomaly_scores = np.array(compute_anomaly_scores(dataset))

    # 4 种融合
    fused_rule_anom = np.array([
        fuse_score(rule_scores[i], anomaly_scores[i], args.anomaly_weight)
        for i in range(len(dataset))
    ])
    fused_all = np.array([
        fuse_score(rule_sem_scores[i], anomaly_scores[i], args.anomaly_weight)
        for i in range(len(dataset))
    ])

    print(f"[4/4] 计算 4 组指标 ...")
    results = {}
    for mode, y_score in [
        ("rule_only", rule_scores),
        ("rule_semantic", rule_sem_scores),
        ("rule_anomaly", fused_rule_anom),
        ("rule_semantic_anomaly", fused_all),
    ]:
        m = metrics_at_threshold(y_true, y_score, threshold=args.threshold)
        st = stealth_metrics(y_true, (y_score >= args.threshold).astype(int), is_stealth)
        m.update(st)
        results[mode] = {
            "metrics": m,
            "y_score": y_score.tolist(),
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full_report = {
        "n_samples": len(dataset),
        "n_positive": int(y_true.sum()),
        "n_negative": int((1 - y_true).sum()),
        "n_stealth": int(is_stealth.sum()),
        "threshold": args.threshold,
        "anomaly_weight": args.anomaly_weight,
        "y_true": y_true.tolist(),
        "is_stealth": is_stealth.tolist(),
        "results": results,
    }
    (out_dir / "query_aware_ablation.json").write_text(
        json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_pr_overlay(results, y_true, out_dir / "query_aware_pr_curves.png")
    plot_stealth_bars(results, out_dir / "query_aware_stealth_recall.png")

    # 控制台打印汇总
    print("\n=== Query-Aware Ablation 结果 ===")
    print(f"{'模式':<24} {'Precision':>10} {'Recall':>8} {'F1':>6} {'AUC':>6} {'AP':>6} {'StealthR':>9}")
    print("-" * 78)
    for mode, data in results.items():
        m = data["metrics"]
        sr = m.get("stealth_recall")
        sr_str = f"{sr:.4f}" if sr is not None else "  N/A"
        print(
            f"{mode:<24} {m['precision']:>10.4f} {m['recall']:>8.4f} "
            f"{m['f1']:>6.4f} {(m['roc_auc'] or 0):>6.4f} "
            f"{m['average_precision']:>6.4f} {sr_str:>9}"
        )

    print(f"\n报告：{out_dir / 'query_aware_ablation.json'}")
    print(f"图表：{out_dir / 'query_aware_pr_curves.png'}, {out_dir / 'query_aware_stealth_recall.png'}")


if __name__ == "__main__":
    main()
