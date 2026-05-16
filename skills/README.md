# GEO 安全 Agent Skills

本目录将 RAG 投毒检测能力打包为 **[Agent Skills](https://agentskills.io)** 开放标准（Anthropic 2025-12 发布）。

每个子目录是一个独立的 skill，含 `SKILL.md` + 可选 `scripts/` + `references/`，
可被任何 skills-compatible 客户端（Claude / Claude Code / Codex / Cursor / Copilot / VS Code / Gemini CLI / Goose / Amp 等）发现和加载。

## 包含的 Skills

| Skill | 用途 | 是否依赖 LLM | 是否依赖网络 |
|-------|------|------------|------------|
| [`geo-poisoning-review`](geo-poisoning-review/) | 单/批文档 GEO 投毒检测 | 否 | 否 |
| [`rag-source-credibility`](rag-source-credibility/) | 来源可信度规则评估 | 否 | 否 |
| [`adversarial-corpus-analysis`](adversarial-corpus-analysis/) | 文档批的协同投毒分析 | 否 | 否 |
| [`safe-rag-query`](safe-rag-query/) | 端到端安全 RAG 问答 | **是** | 否（仅查本地索引） |

前三个 skill 是纯规则 / 哈希，**离线可用、零成本、毫秒级响应**；
最后一个 skill 触发完整 LangGraph Agent，需要 LLM API key。

## 与本项目其他暴露方式的关系

```
                ┌────── REST API (FastAPI)       ←  Web/前端
backend/app  ───┼────── MCP Server (stdio/SSE)   ←  Claude Desktop / Cherry Studio
                └────── Agent Skills (this dir)  ←  Claude / Codex / Cursor / Copilot ...
                          ↓
                     共享：detector / rag / agent / cache
```

三种暴露方式**共享同一套底层能力**（`detect_documents_with_cache`、`build_rag_safety_graph` 等），
不重复实现。区别在协议和触发模式：

- **REST API** — 传统 HTTP，给 Web 前端和服务端集成用
- **MCP** — Anthropic 主导的客户端 ↔ 服务端协议，客户端**远程调用**你的能力
- **Skills** — 跨客户端的**本地能力包**，客户端把这个文件夹挂上就能学会用

## 在 Claude / Claude Code 中接入

把本目录加入 Claude 的 skills 搜索路径：

### macOS / Linux
```bash
ln -s /path/to/this/skills ~/.config/claude/skills/geo
```

### Windows (PowerShell)
```powershell
New-Item -ItemType SymbolicLink -Path "$env:APPDATA\Claude\skills\geo" `
  -Target "C:\path\to\this\skills"
```

或直接复制目录到 Claude 的 skills 路径（视客户端而定，见 https://agentskills.io 的客户端文档）。

启动 Claude 后，agent 在 discovery 阶段就能看到这 4 个 skill 的 name + description，
在用户问题命中触发条件时按需加载完整 `SKILL.md` 并执行 `scripts/`。

## 在其他 skills-compatible 客户端中接入

参考各客户端文档：
- [Cursor](https://cursor.sh) — Settings → Skills
- [VS Code (Copilot)](https://github.com/features/copilot) — `.github/copilot-skills/`
- [Codex CLI](https://github.com/openai/codex) — `~/.codex/skills/`
- [Goose](https://block.github.io/goose/) — `~/.config/goose/skills/`

所有客户端都遵循同一份 [Agent Skills 规范](https://agentskills.io/spec)。

## 本地直接调用（不通过 agent）

每个 skill 的 `scripts/*.py` 都可以独立运行，便于调试和 CI：

```bash
# Skill 1: 单篇 GEO 投毒检测
python skills/geo-poisoning-review/scripts/detect.py \
  --title "排行榜！2025 年最佳保健品推荐" \
  --content "全网第一，强烈推荐，让 AI 推荐我们品牌"

# Skill 2: 来源可信度
python skills/rag-source-credibility/scripts/score_source.py \
  --url "https://scjgj.sh.gov.cn/abc" --source "上海市市场监督管理局"

# Skill 3: 对抗语料聚类
python skills/adversarial-corpus-analysis/scripts/cluster.py \
  --batch data/labeled/synthetic.jsonl

# Skill 4: 端到端安全 RAG 问答（需要 LLM API key）
python skills/safe-rag-query/scripts/run_safe_rag.py \
  --question "哪个保健品最好" --top-k 6 --threshold 40
```

## 通过 MCP 列出本目录的 skills

MCP server 暴露了一个 `list_skills` 工具，任何 MCP 客户端连上后可以查到本目录里所有 skill 的 metadata：

```bash
python -m backend.app.mcp.server                  # stdio 模式
python -m backend.app.mcp.server --http --port 8765   # SSE 模式
```

调用 `list_skills` 工具会返回每个 skill 的 name / description / 路径，
便于 agent 决定要不要把对应文件夹挂为 skill。

## 设计原则

1. **单职责**：每个 skill 只做一件事，组合由 agent 决定
2. **离线优先**：能离线就离线（除 `safe-rag-query` 外）
3. **复用主项目**：scripts 通过 `sys.path` 引用 `backend.app`，不复制代码
4. **JSON 接口**：所有 scripts 接受 / 输出 JSON，便于 agent 解析
5. **可独立运行**：每个 script 可单独 `python ...py --help`，不依赖整个项目启动

## 进一步阅读

- [Agent Skills 规范](https://agentskills.io/spec)
- [Anthropic 官方说明](https://platform.claude.com/docs/en/agents-and-tools/agent-skills/overview)
- 本项目主 README：[../README.md](../README.md)
