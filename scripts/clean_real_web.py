"""清理 data/real_web/unlabeled.jsonl 里的脏数据（PDF 乱码 / 太短 / 重复 URL）。

判定为脏：
- content 长度 < 100
- 非可打印字符比例 > 5%
- URL 以 .pdf / .doc / .zip 等二进制后缀结尾
- URL 重复（保留第一条）

用法：
    python -m scripts.clean_real_web
    python -m scripts.clean_real_web --dry-run    # 只看不动手
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


BINARY_EXTS = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx",
               ".zip", ".rar", ".jpg", ".jpeg", ".png", ".gif", ".mp4")


def is_dirty(rec: dict) -> tuple[bool, str]:
    """返回 (脏, 原因)"""
    content = rec.get("content", "") or ""
    url = (rec.get("url") or "").lower().split("?")[0]

    if url.endswith(BINARY_EXTS):
        return True, "URL 后缀是二进制类型"
    if len(content) < 100:
        return True, f"正文过短 ({len(content)} 字符)"
    bad = sum(1 for c in content if not c.isprintable() and c not in "\n\t ")
    bad_ratio = bad / max(1, len(content))
    if bad_ratio > 0.05:
        return True, f"非可打印字符 {bad_ratio:.1%}（疑似 PDF/二进制乱码）"
    return False, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/real_web/unlabeled.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    path = Path(args.file)
    if not path.exists():
        print(f"未找到 {path}")
        return

    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"加载 {len(rows)} 条")

    kept: list[dict] = []
    dropped: list[tuple[dict, str]] = []
    seen_urls: set[str] = set()

    for r in rows:
        url = r.get("url", "")
        if url in seen_urls:
            dropped.append((r, "URL 重复"))
            continue
        dirty, reason = is_dirty(r)
        if dirty:
            dropped.append((r, reason))
            continue
        kept.append(r)
        seen_urls.add(url)

    print(f"\n保留 {len(kept)} 条，丢弃 {len(dropped)} 条")
    for r, reason in dropped:
        print(f"  [drop] {r['doc_id']} ({r.get('domain', '')[:30]}): {reason}")

    if args.dry_run:
        print("\n(dry-run, 未写入)")
        return

    if dropped:
        # 备份原文件
        backup = path.with_suffix(".jsonl.bak")
        backup.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"\n原文件备份至 {backup}")
        with path.open("w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"已重写 {path}（{len(kept)} 条）")
    else:
        print("\n无需清理。")


if __name__ == "__main__":
    main()
