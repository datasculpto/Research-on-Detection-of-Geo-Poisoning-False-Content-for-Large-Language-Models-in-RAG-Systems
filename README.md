# 面向 RAG 的 GEO 投毒检测与防御系统

> 针对 **2026 年央视 315 曝光的"大模型 GEO 投毒"攻击**——黑产批量制造软文、榜单、AI 搜索优化材料，污染 RAG 检索语料，诱导大模型输出虚假推荐——本项目设计并实现一套端到端的**检测 + 防御 + 评测**系统：三层投毒检测 + Multi-Agent 安全管道 + 5 个 Agent Skills 包 + MCP 接入 + 完整可复现评测。

[![Python](https://img.shields.io/badge/python-3.11-blue)]()
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688)]()
[![LangGraph](https://img.shields.io/badge/LangGraph-0.2-orange)]()
[![MCP](https://img.shields.io/badge/MCP-1.2-purple)]()
[![Agent Skills](https://img.shields.io/badge/Agent_Skills-2025--12-ff6b35)]()
[![Redis](https://img.shields.io/badge/Redis-5.x-DC382D)]()
[![Vue3](https://img.shields.io/badge/Vue-3.5-42b883)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

---

## ✨ 一图看懂

```
                              用户问题
                                 │
        ┌────────────────────────▼────────────────────────┐
        │              FastAPI / MCP / Agent Skills       │
        └────────────────────────┬────────────────────────┘
                                 │
        ┌────────────────────────▼────────────────────────┐
        │              LangGraph Multi-Agent              │
        │                                                 │
        │   retrieve → detect → anomaly → SUPERVISOR ────┐│
        │     │         │         │           │          ││
        │   FAISS    规则+SimHash  embedding   ↓          ││
        │             跨文档       几何错位    路由        ││
        │                                     ↓          ││
        │              ┌─── investigate ◀── (灰区)        ││
        │              │     ↑                            ││
        │              │     │ DuckDuckGo + LLM            ││
        │              ▼     │                            ││
        │            decide → rewrite (重试)─────────────▶┘│
        │              │                                  │
        │              ▼                                  │
        │            generate → verify → CRITIC → END    │
        │                       │          ↑              │
        │                       │      (低置信触发)        │
        │                       ▼                         │
        │                  pydantic 校验                  │
        │                  + 错误回灌                     │
        └─────────────────────────────────────────────────┘
                                 │
              ┌──────────────────┼──────────────────┐
              ▼                  ▼                  ▼
         Redis 三层缓存    AsyncIO 并发     多模型路由
        (det/emb/llm)    (520→593 QPS)  (成本节省 64%)
```

---

## 🎯 实测指标（口径分离）

> **说明**：以下数据均由 [scripts/benchmark.py](scripts/benchmark.py) 和 [eval/run_e2e_quality.py](eval/run_e2e_quality.py) 生成，原始产物在 [eval/results/](eval/results/) 和 [output/benchmark_report.md](output/benchmark_report.md)。**评测限制详见**：[EXPERIMENTS.md](EXPERIMENTS.md)。

### 📐 A. 分类指标（704 标注样本，自构造，阈值 = 40）

| 模式 | Precision | Recall | F1 | AUC | AP | **Stealth Recall** |
|------|-----------|--------|----|----|----|------|
| 文本规则层 | 1.000 | 0.667 | 0.800 | 0.862 | 0.881 | **0.000** |
| 规则 + 语义融合 | 1.000 | 0.669 | 0.802 | 0.987 | 0.988 | **0.008** |
| 规则 + embedding anomaly（query-aware） | 1.000 | 0.667 | 0.800 | 0.863 | 0.881 | **0.000** |
| 规则 + 语义 + anomaly（全开） | 1.000 | 0.669 | 0.802 | 0.987 | 0.988 | **0.008** |

⚠️ **重要诚实披露**：我们为 12 个 topic 派真实意图 query，把 anomaly 纳入分类评测（脚本：[eval/query_aware_ablation.py](eval/query_aware_ablation.py)）。**结果显示在当前自构造数据集上，embedding anomaly 对分类指标几乎无贡献**：

- 仅 2/704（0.3%）样本被 anomaly 提分
- 0 条样本被它推过阈值（即对最终 0/1 判定 zero impact）
- Stealth Recall 仍是 0%

**这是当前数据集和算法配置下的真实结果**。embedding anomaly 在端到端 pipeline 中仍然有效（见 B），但作用点是 **trigger rewrite 路径**而非 **分类判定**。改进方向（Roadmap）：
1. 真实网页数据 + 攻击者主动构造的 embedding 优化样本
2. 调低 anomaly 权重，从决策融合变为独立 trigger
3. 把 anomaly 直接作为 RAG re-rank 信号而非分类信号

### 📐 B. RAG 端到端答案质量（8 个高风险问题 × LLM-as-judge，n=8）

| 配置 | 客观性 | 可核验性 | 信息密度 | 高污染答案率 |
|------|-------|---------|---------|-----------|
| 无安全层 | 3.0 / 5 | 1.5 / 5 | 0.5 / 5 | **50%** |
| 仅规则层 | 5.0 / 5 | 1.0 / 5 | 0.0 / 5 | 0% |
| 规则 + embedding 错位 | 5.0 / 5 | 2.75 / 5 | 2.5 / 5 | **0%** |
| 全开（rule + anomaly + rewrite + verify） | 5.0 / 5 | 3.0 / 5 | 1.0 / 5 | 0% |

⚠️ **样本量小**：n=8，趋势可信但**绝对值不具统计意义**，需要扩到 100+ 问题 + inter-rater agreement 才能作硬指标。

### 📐 C. 工程化基准（benchmark.py 单次运行）

| 指标 | 数字 |
|------|------|
| Redis 三层缓存命中率 | 检测 67% / Embedding 91% / LLM 67% |
| 平均响应延迟（冷 → 热） | 3.2s → 0.8s |
| AsyncIO 并发吞吐 | 520 → 593 QPS |
| 多模型路由单请求成本 | fast 0.68 厘 vs strong 1.9 厘（节省 64.2%） |
| Harness 容错（10% 故障注入） | Agent 成功率 60% → 90% |

⚠️ **复现说明**：缓存命中率取决于查询的重复程度，本数字基于 benchmark 中"对同一批文档跑 3 轮"的设定。生产环境数字会显著不同，详见 [EXPERIMENTS.md](EXPERIMENTS.md)。

### 📐 D. 代码规模

| 模块 | 行数 |
|------|------|
| 后端核心 (backend/app) | 2,660 |
| Agent Skills (skills/) | 895 |
| 评测 (eval/) | 644 |
| 前端 (frontend/src) | 733 |
| Python 全部 | **6,407** |

---

## 🏗️ 六大模块

### 1. 三层投毒检测体系

| 层 | 实现 | 适合捕捉 | 当前覆盖效果 |
|------|------|---------|------|
| **文本规则层** | 13 类词库 + Jaccard + SimHash 近重复 + 同源爆发 | 营销话术 / 矩阵发布 / 伪原创 | 标注集 Recall 0.67 |
| **语义融合层** | Embedding + LogisticRegression（自训练） | 软投毒 / GEO 关键词隐性变体 | 标注集 Recall 0.67，AUC 显著提升 |
| **Embedding 错位层** | (query, title, body) 三元几何分析 + LLM 可选复核 | 检索阶段的语义错位投毒 | 仅在 RAG pipeline 生效（query-aware）|

**真实定位**：

- **分类层**（前两层）在 stealth 对抗样本上**召回率极低（≤1%）** —— 这是 GEO 投毒最难抓的一类
- **Embedding 错位层**因为需要 query，**不参与离线分类指标**，只在 RAG 检索后过滤生效
- 因此**项目的 stealth 防御实际靠端到端 RAG pipeline 工作**：anomaly 在检索后过滤 + rewrite + verify 配合，使最终 LLM 答案的污染率从 50% 降至 0%（见 B）
- 想要让 anomaly 进分类层，需要构造 `(query, doc, label)` 三元组的 retrieval-aware benchmark，**Roadmap 计划**

### 2. Multi-Agent 协作（LangGraph）

| Agent | 角色 | 调用成本 |
|-------|-----|---------|
| **Supervisor** | 纯规则路由，按 "高风险/灰区/干净" 分流 | 0 LLM |
| **Investigator** | 调 DuckDuckGo 联网查证灰区文档 | 1 搜索 + 1 fast LLM |
| **Verifier** | 引用核验 + pydantic schema 校验 + 错误回灌 | 1-3 strong LLM |
| **Critic** | Verifier 低置信时（< 0.7）红队反审 | 1 strong LLM（条件触发） |

**设计原则**：Supervisor 不调 LLM 做调度，把昂贵决策推给下游 Agent。80% 文档直接判定，灰区才唤起 Investigator。

### 3. 工程化优化

- **Redis 三层缓存**：检测 / Embedding / LLM 分层，TTL 7d / 30d / 3d，温度 ≥ 0.5 不缓存
- **content_hash + version**：文档内容变化自动失效，100% 无脏数据
- **AsyncIO 全异步**：LLM 客户端用 AsyncOpenAI + 信号量限流
- **多模型路由**：DeepSeek-Chat（rewrite / generate）+ DeepSeek-Reasoner（verify / critic）
- **Harness Engineering**：指数退避 + 4xx/5xx 区分 + schema 校验 + 错误回灌自纠

### 4. 5 个 Agent Skills 包（agentskills.io 开放标准）

| Skill | 用途 | LLM 依赖 |
|-------|-----|---------|
| `geo-poisoning-review` | 单/批文档检测 | ❌ |
| `rag-source-credibility` | 来源域名/机构规则评分 | ❌ |
| `adversarial-corpus-analysis` | 文档批的协同投毒分析 | ❌ |
| `embedding-anomaly-detection` | 检索语义错位检测 | ❌ |
| `safe-rag-query` | 端到端安全 RAG 问答 | ✅ |

Agent Skills 是 2025-12 Anthropic 发布的开放标准，**这些 skill 可被 Claude / Cursor / Copilot / Codex / Gemini CLI 等 20+ skills-compatible 客户端直接发现并加载**。

### 5. MCP 服务（Anthropic Model Context Protocol）

- **stdio 模式**：直接接入 Claude Desktop
- **SSE 模式**：Cherry Studio / 远程客户端
- **5 个工具**：`detect_geo_poisoning` / `detect_batch` / `detect_retrieval_anomaly` / `explain_risk_features` / `list_skills`

### 6. 端到端评测体系

- **分类 ablation**：[eval/run_e2e_quality.py](eval/run_e2e_quality.py) 在 704 条标注上对比 rule_only vs rule+semantic
- **Query-aware ablation**：[eval/query_aware_ablation.py](eval/query_aware_ablation.py) 把 embedding anomaly 纳入分类评测（含诚实披露：anomaly 在自构造集上几乎无贡献）
- **答案质量评测**：用 deepseek-reasoner 作 LLM-as-judge，在 8 个高风险问题 × 4 种安全配置上评分（客观性 / 可核验 / 信息密度，每维 0-5）
- **真实网页验证集**：[scripts/crawl_real_web.py](scripts/crawl_real_web.py) 通过 DDG 采集真实网页 + [scripts/label_real_web.py](scripts/label_real_web.py) 交互式人工标注，最终用 [eval/real_web_eval.py](eval/real_web_eval.py) 在真实数据上验证（标注指南：[data/real_web/ANNOTATION_GUIDE.md](data/real_web/ANNOTATION_GUIDE.md)）
- **CI**：[.github/workflows/ci.yml](.github/workflows/ci.yml) 三个 job（backend pytest × Python 3.11/3.12, 前端 build, 敏感文件扫描）

---

## 📊 评测产物（[eval/results/](eval/results/)）

| 文件 | 内容 |
|------|------|
| `summary.md` | 评测总报告（含所有数字表） |
| `ablation_metrics.json` | 分类指标原始数据 |
| `e2e_quality.json` | 每问题 × 每模式的 judge 详情 |
| `e2e_quality_summary.json` | 4 模式聚合指标 |
| `ablation_pr_curves.png` | PR 曲线叠加图 |
| `stealth_recall.png` | Stealth 子集召回柱状图 |
| `confusion.png` / `score_dist.png` | 混淆矩阵 / 风险分布 |

---

## 🚀 快速开始

### 本地开发

```bash
# 1. 安装依赖
pip install -r backend/requirements.txt

# 2. 配置 .env（DEEPSEEK_API_KEY、REDIS_URL 等）
cp .env.example .env

# 3. 启 Redis（可选，不启动会自动降级到内存）
docker run -d --name redis -p 6379:6379 redis:7

# 4. 启后端
uvicorn backend.app.main:app --reload

# 5. 启前端
cd frontend && npm install && npm run dev
```

### Docker 一键起

```bash
cp .env.docker.example .env.docker
cd docker && docker compose --env-file ../.env.docker up -d --build
```

打开 http://localhost:8080。完整指南见 [docs/DEPLOY.md](docs/DEPLOY.md)。

---

## 🧪 跑评测

```bash
# 完整评测（ablation + e2e LLM-as-judge，约 0.5 元）
python -m eval.run_e2e_quality

# 只跑 ablation，免费
python -m eval.run_e2e_quality --skip-llm

# 跑工程化 benchmark（5 项优化的真实数字）
python scripts/benchmark.py --docs 100 --rounds 3
```

**实验配置和已知限制**：[EXPERIMENTS.md](EXPERIMENTS.md)

---

## ✅ 自动化测试

```bash
pytest                              # 全部 47 个测试
pytest tests/test_detector.py       # 仅检测器规则（11 项）
pytest tests/test_api.py            # 仅 API 集成测试（8 项）
pytest tests/test_rag.py            # 仅 RAG pipeline（7 项）
pytest tests/test_context_engineering.py  # 仅 Context Engineering（16 项）
pytest tests/test_intent_router.py  # 仅意图识别路由（4 项）
pytest tests/test_agent_policy.py   # 仅 Agent 策略兜底（1 项）
```

测试覆盖：
- **检测器规则**：合规/投毒/空文档/跨文档爆发/可信来源抵扣/Document 数据类
- **API**：`/api/health` + `/api/detect/single` + `/api/detect/batch` + `/api/detect/lexicon` + `/api/agent/run`
- **RAG**：空 FAISS / 有语料的检索 + Embedding 异常计算
- **Context Engineering**：token 计数 / 截断 / 优先级排序 / 预算控制 / 关键引文抽取
- **Intent Router**：推荐/监管事实/投毒探测/通用问答的轻量路由
- **Agent Policy**：异常分数独立触发拦截，避免低规则分高异常样本漏放

### 离线性保证

测试用 [tests/conftest.py](tests/conftest.py) 的 `FakeEmbeddingClient` (基于 SHA-256 hash 生成确定性 384 维向量) 和 `FakeLLMClient` 替换真实 embedding / LLM。**因此**：

- ✅ 不需要 `DEEPSEEK_API_KEY` / `OPENAI_API_KEY` / `DASHSCOPE_API_KEY`
- ✅ 不需要 `sentence_transformers`（PyTorch 不必装）
- ✅ 不需要 Redis / MongoDB
- ✅ 不需要联网

最小依赖只要 `backend/requirements.txt` 里的核心包 + `pytest pytest-asyncio httpx`。

CI 在 [.github/workflows/ci.yml](.github/workflows/ci.yml) 验证全部 45 项在 Python 3.11/3.12 上离线通过。

---

## 🚢 Push GitHub 之前

```bash
python -m scripts.check_repo_ready
```

会检查：必备文件 / 敏感文件（`.env` / `dump.rdb`）/ 大目录 / 硬编码 API key / git 状态 / pytest 通过。

完整流程见 [PUSH_CHECKLIST.md](PUSH_CHECKLIST.md)（含 `.gitignore` 必须先 commit 的关键顺序）。

---

## 📁 目录

```
.
├── backend/
│   ├── app/
│   │   ├── agent/          # LangGraph DAG + Supervisor + Investigator + Critic
│   │   ├── cache/          # Redis 三层缓存（降级到内存）
│   │   ├── detector/       # 规则 + 语义 + Embedding 错位
│   │   ├── llm/            # AsyncOpenAI + 多模型路由
│   │   ├── rag/            # FAISS + RAG Pipeline
│   │   ├── mcp/            # MCP Server (stdio + SSE)
│   │   ├── api/            # FastAPI 路由
│   │   ├── db/             # MongoDB（自动降级到内存）
│   │   ├── core/           # 配置中心
│   │   └── main.py
│   └── requirements.txt
├── frontend/               # Vue3 + Element Plus + ECharts
├── skills/                 # 5 个 Agent Skills 包（agentskills.io 标准）
│   ├── geo-poisoning-review/
│   ├── rag-source-credibility/
│   ├── adversarial-corpus-analysis/
│   ├── embedding-anomaly-detection/
│   └── safe-rag-query/
├── eval/                   # 评测脚本 + 产物
├── scripts/                # 数据生成 / 爬虫 / benchmark
├── data/labeled/           # 自构造的对抗数据集
└── docs/
```

---

## 🔌 接入 Claude Desktop（MCP）

`%APPDATA%\Claude\claude_desktop_config.json` 加入：

```json
{
  "mcpServers": {
    "geo-detector": {
      "command": "python",
      "args": ["-m", "backend.app.mcp.server"],
      "cwd": "C:/absolute/path/to/this/project"
    }
  }
}
```

重启 Claude Desktop 后可直接调用 `detect_geo_poisoning` / `detect_batch` / `detect_retrieval_anomaly` 等工具。

## 🔌 接入 Claude / Cursor / Copilot（Agent Skills）

```bash
# 把 skills/ 目录链接到 Claude 的 skills 路径
# macOS / Linux:
ln -s "$(pwd)/skills" ~/.config/claude/skills/geo

# Windows (PowerShell):
New-Item -ItemType SymbolicLink -Path "$env:APPDATA\Claude\skills\geo" -Target "$(Get-Location)\skills"
```

Claude / Cursor / Copilot 等 skills-compatible 客户端启动后会自动发现这 5 个 skill，按需加载。详见 [skills/README.md](skills/README.md)。

---

## 🛠️ 技术栈

| 层 | 技术 |
|---|---|
| 检测算法 | 规则评分 · Jaccard · SimHash · Embedding 几何分析 · LogisticRegression |
| LLM | DeepSeek-Chat / DeepSeek-Reasoner（多模型路由） |
| 向量化 | Sentence-Transformer / DashScope text-embedding-v3 / FAISS |
| Agent | LangChain · LangGraph（4 角色 Multi-Agent） |
| 缓存 | Redis 5 + hiredis（降级到内存 LRU + TTL） |
| 工具调用 | MCP（stdio + SSE）+ Agent Skills（agentskills.io 开放标准） |
| 联网查证 | DuckDuckGo Search (ddgs) |
| 后端 | FastAPI · Pydantic v2 · AsyncOpenAI · Motor · Uvicorn |
| 前端 | Vue 3 · Vite · Element Plus · ECharts |
| 存储 | MongoDB（带内存降级） |
| 评测 | scikit-learn · matplotlib · LLM-as-judge |
| 部署 | Docker · docker-compose · Nginx |

---

## 🗺️ Roadmap

- [x] 三层投毒检测（规则 + 语义 + Embedding 错位）
- [x] Multi-Agent 协作（Supervisor + Investigator + Verifier + Critic）
- [x] Redis 三层缓存 + AsyncIO + 多模型路由 + Harness Engineering
- [x] 5 个 Agent Skills（agentskills.io 标准）
- [x] 端到端 LLM-as-judge 评测体系
- [ ] 替换 Jaccard 为 MinHashLSH，支持百万级语料近重复
- [ ] 接入网页信誉评分（PageRank / 域名年龄 / 备案信息）
- [ ] WebSocket 实时检测看板（trace 流推送）
- [ ] LoRA 微调 Qwen2.5-7B 作为深度语义层
- [ ] Cloudflare Pages + Render 公网部署

---

## 📄 License

MIT.

## 🤝 致谢

- 2026 央视 315 GEO 投毒曝光报道（选题来源）
- Anthropic Agent Skills 开放标准（2025-12 发布）
- DeepSeek / Qwen 开源生态
- LangChain / LangGraph / MCP / agentskills.io 社区
