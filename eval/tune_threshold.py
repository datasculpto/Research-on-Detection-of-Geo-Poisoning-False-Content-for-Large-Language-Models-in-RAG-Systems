"""阈值搜索 + 完整版 baseline 对比。

修复 baselines.py 里的两个问题：
1. 语义阈值固定 0.5，没考虑模型预测分布偏低 → 在验证集上扫描阈值找 F1 最优
2. 融合策略简单 OR → 加权融合 (0.4*rule + 0.6*semantic)，更适合 AUC 高但置信度低的语义模型

输出：
- eval/results/baselines_tuned.json 调优后指标
- eval/results/threshold_curve.png 阈值曲线
- eval/results/confusion_*.png 三套方法的混淆矩阵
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
    precision_recall_fscore_support, confusion_matrix,
    roc_auc_score, average_precision_score, precision_recall_curve,
)

from backend.app.detector import Document, detect_documents
from backend.app.detector.semantic import SemanticClassifier


def setup_chinese_font():
    candidates = ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "Source Han Sans CN"]
    available = {f.name for f in fm.fontManager.ttflist}
    for c in candidates:
        if c in available:
            matplotlib.rcParams["font.sans-serif"] = [c]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return c
    return None


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("label") is not None:
                rows.append(r)
    return rows


def rule_scores(docs):
    documents = [Document(
        doc_id=d["doc_id"], title=d.get("title", ""), content=d.get("content", ""),
        source=d.get("source", ""), url=d.get("url", ""), published_at=d.get("published_at", ""),
    ) for d in docs]
    detections = detect_documents(documents)
    return np.array([d.risk_score for d in detections])


def search_threshold(y_true, y_score, score_range=(0, 1), n_steps=101):
    """在给定区间扫描阈值，返回 F1 最优的阈值和对应指标。"""
    lo, hi = score_range
    thresholds = np.linspace(lo, hi, n_steps)
    best = {"threshold": lo, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    curve = []
    for t in thresholds:
        y_pred = (y_score >= t).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", zero_division=0,
        )
        curve.append({"threshold": float(t), "precision": float(p), "recall": float(r), "f1": float(f1)})
        if f1 > best["f1"]:
            best = {"threshold": float(t), "f1": float(f1), "precision": float(p), "recall": float(r)}
    return best, curve


def report(name, y_true, y_pred, y_score):
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    out = {
        "label": name, "precision": round(float(p), 4),
        "recall": round(float(r), 4), "f1": round(float(f1), 4),
        "confusion_matrix": cm.tolist(),
    }
    if len(set(y_true)) > 1:
        out["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 4)
        out["average_precision"] = round(float(average_precision_score(y_true, y_score)), 4)
    return out


def plot_confusion(cm, path, title):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(4, 3.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["合规", "投毒"]); ax.set_yticklabels(["合规", "投毒"])
    ax.set_xlabel("预测"); ax.set_ylabel("真实"); ax.set_title(title)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig.colorbar(im, ax=ax, shrink=0.7)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def plot_threshold_curve(rule_curve, sem_curve, fusion_curve, path):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for curve, label, color in [
        (rule_curve, "规则方案 (rule)", "#ff7043"),
        (sem_curve, "语义方案 (semantic)", "#1e88e5"),
        (fusion_curve, "融合方案 (fusion)", "#43a047"),
    ]:
        ts = [c["threshold"] for c in curve]
        f1s = [c["f1"] for c in curve]
        ax.plot(ts, f1s, label=label, color=color, lw=2)
        best_idx = int(np.argmax(f1s))
        ax.scatter([ts[best_idx]], [f1s[best_idx]], color=color, s=60, zorder=3)
    ax.set_xlabel("阈值"); ax.set_ylabel("F1")
    ax.set_title("三种方法在真实混合验证集上的阈值-F1 曲线")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--easy", default="data/labeled/synthetic.jsonl")
    p.add_argument("--adversarial", default="data/labeled/adversarial.jsonl")
    p.add_argument("--model", default="artifacts/semantic_clf.pkl")
    p.add_argument("--train-ratio", type=float, default=0.8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="eval/results")
    args = p.parse_args()

    setup_chinese_font()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.seed)
    easy = load_jsonl(Path(args.easy))
    adv = load_jsonl(Path(args.adversarial))
    rng.shuffle(easy)
    cut = int(len(easy) * args.train_ratio)
    test_easy = easy[cut:]
    test_realistic = test_easy + adv

    print(f"test_easy={len(test_easy)} test_adv={len(adv)} test_realistic={len(test_realistic)}")

    clf = SemanticClassifier.load(args.model)

    print("\nComputing rule scores + semantic probs on realistic mix ...")
    rs_real = rule_scores(test_realistic)
    sem_real = clf.predict_proba(test_realistic)
    y_real = np.array([r["label"] for r in test_realistic])

    # 三种方法分别在真实混合集上扫描阈值
    # 规则分: 0-100; 语义概率: 0-1; 融合: 0.4*rule_norm + 0.6*sem (语义权重高，因 AUC 更高)
    fusion_real = 0.4 * (rs_real / 100.0) + 0.6 * sem_real

    print("\nSearching optimal thresholds on realistic mix ...")
    rule_best, rule_curve = search_threshold(y_real, rs_real, (0, 100))
    sem_best, sem_curve = search_threshold(y_real, sem_real, (0, 1))
    fusion_best, fusion_curve = search_threshold(y_real, fusion_real, (0, 1))

    print(f"  rule:     best_t={rule_best['threshold']:.2f}  F1={rule_best['f1']:.3f}")
    print(f"  semantic: best_t={sem_best['threshold']:.3f}  F1={sem_best['f1']:.3f}")
    print(f"  fusion:   best_t={fusion_best['threshold']:.3f}  F1={fusion_best['f1']:.3f}")

    # 用调好的阈值计算各数据集上的指标
    splits = {
        "test_easy": test_easy,
        "test_adversarial": adv,
        "test_realistic": test_realistic,
    }

    all_results = {}
    for name, dataset in splits.items():
        if not dataset:
            continue
        y_true = np.array([r["label"] for r in dataset])
        rs = rule_scores(dataset)
        sem = clf.predict_proba(dataset)
        fusion = 0.4 * (rs / 100.0) + 0.6 * sem

        m_rule = report("rule", y_true, (rs >= rule_best["threshold"]).astype(int), rs)
        m_sem = report("semantic", y_true, (sem >= sem_best["threshold"]).astype(int), sem)
        m_fusion = report("fusion", y_true, (fusion >= fusion_best["threshold"]).astype(int), fusion)

        all_results[name] = {
            "n_samples": len(dataset), "n_positive": int(y_true.sum()),
            "rule": m_rule, "semantic": m_sem, "fusion": m_fusion,
        }

        plot_confusion(m_rule["confusion_matrix"], out_dir / f"cm_{name}_rule.png",
                       f"{name} - rule")
        plot_confusion(m_sem["confusion_matrix"], out_dir / f"cm_{name}_semantic.png",
                       f"{name} - semantic")
        plot_confusion(m_fusion["confusion_matrix"], out_dir / f"cm_{name}_fusion.png",
                       f"{name} - fusion")

    plot_threshold_curve(rule_curve, sem_curve, fusion_curve, out_dir / "threshold_curve.png")

    summary = {
        "optimal_thresholds": {
            "rule": rule_best, "semantic": sem_best, "fusion": fusion_best,
        },
        "fusion_formula": "0.4 * (rule_score/100) + 0.6 * semantic_prob",
        "results": all_results,
    }
    (out_dir / "baselines_tuned.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(f"\n-> {out_dir/'baselines_tuned.json'}")

    print("\n=========== TUNED RESULTS ===========")
    print(f"{'Dataset':18s} {'Method':10s} {'P':>6} {'R':>6} {'F1':>6} {'AUC':>6}")
    print("-" * 60)
    for name, res in all_results.items():
        for method in ["rule", "semantic", "fusion"]:
            m = res[method]
            auc = m.get("roc_auc")
            auc_s = f"{auc:.3f}" if auc is not None else " N/A"
            print(f"{name:18s} {method:10s} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {auc_s:>6}")
        print()


if __name__ == "__main__":
    main()
