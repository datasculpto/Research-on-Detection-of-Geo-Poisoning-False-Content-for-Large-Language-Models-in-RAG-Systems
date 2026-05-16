"""Push 前自检：扫描敏感文件、缺失文件、占位 key 残留。

用法：
    python -m scripts.check_repo_ready
    python -m scripts.check_repo_ready --strict   # 任何警告都退出非 0

退出码：
    0 = 全部通过，可以 push
    1 = 有阻塞项
    2 = 有警告（--strict 时退出非 0）
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 必须存在的文件
REQUIRED = [
    "README.md",
    "EXPERIMENTS.md",
    ".env.example",
    ".gitignore",
    "pytest.ini",
    "backend/requirements.txt",
    "frontend/package.json",
    "tests/conftest.py",
    ".github/workflows/ci.yml",
]

# 绝对不能提交（即使在 .gitignore 里）
SENSITIVE_FILES = [
    ".env",
    ".env.local",
    "dump.rdb",
]

# 不能提交的目录
SENSITIVE_DIRS = [
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    "output",
    "data/rag_index",
    "data/rag_index_full",
    "eval/results",  # 评测产物可大可小，含 PNG/JSON
    "artifacts",
]

# 敏感字符串模式（防止 API key 硬编码）
SECRET_PATTERNS = [
    (r"sk-[a-zA-Z0-9]{20,}", "OpenAI / DeepSeek API key"),
    (r"hf_[a-zA-Z0-9]{30,}", "HuggingFace token"),
    (r"AKIA[A-Z0-9]{16}", "AWS access key"),
]


def header(s: str):
    print(f"\n{'=' * 60}\n  {s}\n{'=' * 60}")


def check_required_files() -> list[str]:
    """必备文件存在性"""
    missing = []
    for f in REQUIRED:
        if not (ROOT / f).exists():
            missing.append(f)
    return missing


def check_sensitive_files() -> list[str]:
    """检查根目录和子目录有没有不该交付的文件"""
    found = []
    for name in SENSITIVE_FILES:
        for path in ROOT.rglob(name):
            if "node_modules" in path.parts or ".git" in path.parts:
                continue
            found.append(str(path.relative_to(ROOT)))
    return found


def check_sensitive_dirs() -> list[str]:
    """检查工作目录有没有大目录（提示用户 .gitignore 必须屏蔽）"""
    found = []
    for name in SENSITIVE_DIRS:
        # 只查直接路径（避免 node_modules/balanced-match/__pycache__ 这种噪声）
        target = ROOT / name
        if target.exists():
            try:
                size_kb = sum(p.stat().st_size for p in target.rglob("*") if p.is_file()) // 1024
            except Exception:
                size_kb = 0
            found.append(f"{name} (~{size_kb} KB)")
    return found


def scan_secrets_in_tracked_files() -> list[tuple[str, str, str]]:
    """扫描所有非屏蔽的文本文件，找硬编码的 API key。

    跳过：node_modules、.git、二进制文件、.env*、.example、test_dummy
    """
    findings = []
    skip_dirs = {".git", "node_modules", "__pycache__", ".pytest_cache",
                 "output", "data", "eval/results", "artifacts", ".vite",
                 "dist", "build"}
    skip_suffixes = {".lock", ".png", ".jpg", ".jpeg", ".gif", ".ico",
                     ".pkl", ".faiss", ".rdb", ".pdf", ".woff", ".ttf"}

    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        # 跳过敏感目录
        if any(p in skip_dirs for p in rel.parts):
            continue
        if path.suffix.lower() in skip_suffixes:
            continue
        if path.name.startswith(".env"):
            continue
        if "example" in path.name.lower():
            continue

        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue

        for pattern, label in SECRET_PATTERNS:
            for m in re.finditer(pattern, text):
                snippet = text[max(0, m.start() - 20): m.end() + 5]
                # 排除明显的占位符
                if "test-dummy" in snippet or "your_" in snippet or "xxx" in snippet:
                    continue
                findings.append((str(rel), label, snippet[:80]))
    return findings


def check_git_init() -> bool:
    """检查是不是 Git 仓库"""
    return (ROOT / ".git").exists()


def check_pytest_passes() -> bool:
    """跑一次 pytest 确认能过"""
    try:
        env = os.environ.copy()
        env["PYTHONIOENCODING"] = "utf-8"
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-x", "-q"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=120,
        )
        return result.returncode == 0
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true", help="任何警告都退出非 0")
    ap.add_argument("--skip-pytest", action="store_true", help="跳过 pytest（更快但风险高）")
    args = ap.parse_args()

    blockers: list[str] = []
    warnings: list[str] = []

    # 1. 必备文件
    header("[1] 必备文件检查")
    missing = check_required_files()
    if missing:
        for f in missing:
            blockers.append(f"缺少必备文件: {f}")
            print(f"  [X] {f}")
    else:
        print("  OK: 全部存在")

    # 2. 敏感文件
    header("[2] 敏感文件扫描")
    sensitive = check_sensitive_files()
    if sensitive:
        for f in sensitive:
            blockers.append(f"工作目录含敏感文件（即使 .gitignore 屏蔽，新手仍可能误 add）: {f}")
            print(f"  [X] {f}")
        print(f"\n  操作：rm 它们，或确认 .gitignore 已在第一个 commit 里。")
    else:
        print("  OK: 无 .env / dump.rdb")

    # 3. 大目录
    header("[3] 大目录提示（.gitignore 必须屏蔽）")
    big_dirs = check_sensitive_dirs()
    if big_dirs:
        for d in big_dirs:
            warnings.append(f"大目录: {d}")
            print(f"  [!] {d}")
        print(f"\n  这些已被 .gitignore 屏蔽，但 `git add .` 前请 `git check-ignore -v` 一遍。")
    else:
        print("  OK: 无大目录")

    # 4. 硬编码 key
    header("[4] 硬编码 secret 扫描")
    secrets = scan_secrets_in_tracked_files()
    if secrets:
        for path, label, snippet in secrets:
            blockers.append(f"硬编码 secret 在 {path}: {label}")
            print(f"  [X] {path}")
            print(f"      [{label}] ...{snippet}...")
    else:
        print("  OK: 无硬编码 key")

    # 5. git 状态
    header("[5] Git 初始化状态")
    if check_git_init():
        print("  OK: 已是 Git 仓库")
    else:
        warnings.append("还不是 Git 仓库")
        print("  [!] 不是 Git 仓库，下一步 `git init`")

    # 6. pytest
    if not args.skip_pytest:
        header("[6] Pytest 离线运行")
        if check_pytest_passes():
            print("  OK: pytest 离线通过")
        else:
            blockers.append("pytest 未通过")
            print("  [X] pytest 失败（跑 `pytest -v` 查具体）")

    # 汇总
    header("汇总")
    print(f"阻塞项 (blockers): {len(blockers)}")
    for b in blockers:
        print(f"  [X] {b}")
    print(f"\n警告项 (warnings): {len(warnings)}")
    for w in warnings:
        print(f"  [!] {w}")

    if blockers:
        print("\n结论: 不要 push。先修阻塞项。")
        sys.exit(1)
    if args.strict and warnings:
        print("\n结论: --strict 模式下警告也算失败。")
        sys.exit(2)
    print("\n结论: 通过，可以 push。")
    sys.exit(0)


if __name__ == "__main__":
    main()
