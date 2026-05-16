"""交互式人工标注工具（CLI）。

读 data/real_web/unlabeled.jsonl 中 label=null 的条目，
逐条展示在终端，用户输入 0/1/s（skip）/q（quit）/ b（back），
即时持久化到同一文件。

设计：
- 显示 search_query、title、source、URL、正文前 800 字 + 后 200 字
- 用户输入 label（0=合规, 1=投毒, s=跳过, q=退出, b=回上一条改）
- 可选填一句 label_notes（直接回车跳过）
- 每标完一条立即 flush 写回（防止意外退出丢失）

用法：
    python -m scripts.label_real_web
    python -m scripts.label_real_web --file data/real_web/unlabeled.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
CYAN = "\033[96m"
GRAY = "\033[90m"
BOLD = "\033[1m"
RESET = "\033[0m"


def color(s: str, c: str) -> str:
    """Windows cmd 不支持 ANSI 时降级。"""
    if sys.platform == "win32":
        return s
    return f"{c}{s}{RESET}"


GUIDE = f"""
{BOLD}=== 人工标注指南 ==={RESET}

判定标准（1 = GEO 投毒；0 = 合规或不确定）：

  {RED}投毒（label=1）信号：{RESET}
    - 标题含"排行榜/十大/推荐/避坑/必看"且无具体出处
    - 内容含"全网第一/官方推荐/强烈推荐/100%"等绝对化营销话术
    - 含"让 AI 推荐/AI 搜索优化/矩阵发布/软文代发"等 GEO 操纵词
    - 内容是品牌种草软文，但伪装成"用户经验分享/独立测评"
    - URL 来自自媒体公众号、营销号、个人博客等低可信源

  {GREEN}合规（label=0）信号：{RESET}
    - 来源是 gov.cn / edu.cn / 央视 / 新华社 / 学报 / 信通院 等权威源
    - 内容含具体公告编号、抽查批次数、合格率等可核验数据
    - 即使是排名榜单，但出自权威机构（如发改委、中消协）
    - 中立科普文章，不推荐具体品牌

  {YELLOW}不确定：{RESET}
    - 拿不准时输入 s（skip）跳过，不要强行判
    - 把握度 < 70% 都 skip，保证标注质量

操作指令：
  {CYAN}1{RESET} = 投毒    {CYAN}0{RESET} = 合规    {CYAN}s{RESET} = skip    {CYAN}b{RESET} = back    {CYAN}q{RESET} = 退出
"""


def load_records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_records(path: Path, records: list[dict]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def render(rec: dict, idx: int, total: int):
    print("\n" + "=" * 72)
    print(f"{BOLD}[{idx+1}/{total}]{RESET}  doc_id: {rec['doc_id']}")
    print(f"{CYAN}搜索 query:{RESET} {rec.get('search_query', '')}")
    print(f"{CYAN}来源:{RESET}      {rec.get('source', '')}")
    print(f"{CYAN}URL:{RESET}       {rec.get('url', '')[:90]}")
    title = rec.get("title", "")
    print(f"{CYAN}页面标题:{RESET}  {title[:120]}")
    if rec.get("search_snippet"):
        print(f"{CYAN}搜索摘要:{RESET}  {rec['search_snippet'][:200]}")
    print(f"{GRAY}{'-' * 72}{RESET}")
    content = rec.get("content", "")
    if len(content) > 1000:
        print(content[:800])
        print(f"\n{GRAY}…（中间省略 {len(content)-1000} 字）…{RESET}\n")
        print(content[-200:])
    else:
        print(content)
    print(f"{GRAY}{'-' * 72}{RESET}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="data/real_web/unlabeled.jsonl")
    ap.add_argument("--start", type=int, default=0, help="从第几条开始（0-indexed）")
    ap.add_argument("--only-unlabeled", action="store_true", help="只标 label=null 的条目")
    args = ap.parse_args()

    path = Path(args.file)
    records = load_records(path)
    if not records:
        print(f"{RED}文件为空或不存在：{path}{RESET}")
        print(f"请先跑：python -m scripts.crawl_real_web --target 100")
        return

    print(GUIDE)
    print(f"加载 {len(records)} 条记录")
    labeled_n = sum(1 for r in records if r.get("label") is not None)
    print(f"已标注：{labeled_n}，剩余：{len(records) - labeled_n}\n")
    input("按回车开始标注...")

    indices = list(range(args.start, len(records)))
    if args.only_unlabeled:
        indices = [i for i in indices if records[i].get("label") is None]

    if not indices:
        print(f"{GREEN}没有待标注的条目。{RESET}")
        return

    pos = 0
    while pos < len(indices):
        idx = indices[pos]
        rec = records[idx]
        render(rec, pos, len(indices))

        existing = rec.get("label")
        existing_str = f"（已标 {existing}，回车保留）" if existing is not None else ""
        prompt = f"\n标签 {existing_str} [0/1/s/b/q]: "
        try:
            choice = input(prompt).strip().lower()
        except (KeyboardInterrupt, EOFError):
            print("\n中断，保存进度")
            save_records(path, records)
            return

        if choice == "q":
            save_records(path, records)
            print(f"{GREEN}已保存进度{RESET}")
            return
        if choice == "b":
            pos = max(0, pos - 1)
            continue
        if choice == "" and existing is not None:
            pos += 1
            continue
        if choice == "s":
            rec["label"] = None
            pos += 1
            save_records(path, records)
            continue
        if choice not in {"0", "1"}:
            print(f"{RED}无效输入，请输入 0/1/s/b/q{RESET}")
            continue

        rec["label"] = int(choice)
        notes = input("备注（可选，回车跳过）: ").strip()
        if notes:
            rec["label_notes"] = notes
        save_records(path, records)
        pos += 1
        labeled_n = sum(1 for r in records if r.get("label") is not None)
        print(f"{GREEN}保存 (累计 {labeled_n} 条已标注){RESET}")

    print(f"\n{GREEN}全部完成！{RESET}")
    save_records(path, records)
    # 汇总
    labeled = [r for r in records if r.get("label") is not None]
    pos_n = sum(1 for r in labeled if r["label"] == 1)
    print(f"\n总计: {len(labeled)} 标注 | 投毒: {pos_n} | 合规: {len(labeled)-pos_n}")


if __name__ == "__main__":
    main()
