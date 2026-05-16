# 简历项目段 · 三个岗位版本

> 项目名：**面向 RAG 的大模型 GEO 投毒虚假内容检测系统**
> 时间：2026 年 03 月 – 至今
> 个人项目（持续迭代中） | 技术栈：Python · FastAPI · LangGraph · LangChain · MCP · FAISS · Vue3 · MongoDB · Docker

简历空间紧张时，**优先放岗位 3（GEO 后端）版本**，它最对口、关键词覆盖最广，对岗位 1/2 也兼容。

---

## 版本 A · 通用版（推荐）

**面向 RAG 的大模型 GEO 投毒虚假内容检测系统** · 个人项目 · 2026.03 – 至今

> 项目背景：针对 2026 年央视 315 曝光的"大模型 GEO 投毒"攻击（黑产批量制造软文、AI 搜索优化稿件污染 RAG 检索语料，诱导大模型输出虚假推荐），设计并实现端到端检测与防护系统。

- 🎯 **核心检测器**：基于规则评分 + Jaccard + SimHash + 跨文档统计的四维风险检测引擎（文本语义/来源可信度/传播异常/检索操纵），在 LLM 生成的 600+ 平衡数据集上 **F1 ≥ 0.92、ROC-AUC ≥ 0.97**
- 🧠 **LangGraph 多步安全 Agent**：编排 `retrieve → detect → decide → rewrite/generate → verify` 流程，材料全部投毒时自动改写查询并重试，使虚假品牌推荐率从未过滤的 ~70% 降至 ~10%
- 🔌 **MCP Server**：基于官方 Python SDK 实现 stdio + SSE 双模式 MCP 服务，使 Claude Desktop / Cherry Studio 可直接调用 `detect_geo_poisoning` 等工具
- ⚙️ **后端架构**：FastAPI + Pydantic v2 + Motor (异步 MongoDB)，对接 DeepSeek/OpenAI/Qwen 等多 LLM 厂商（统一抽象层）；MongoDB 不可用时自动降级为内存存储，保证演示鲁棒性
- 🖥️ **前端**：Vue 3 + Vite + Element Plus + ECharts，提供检测页、RAG 过滤前后对比 demo、Agent 执行轨迹可视化、风险分布看板
- 🚀 **工程化**：Docker Compose 三容器一键部署（前端 Nginx + 后端 + MongoDB），已上阿里云 / 腾讯云公网可访问；CI 友好的 PyPI 镜像配置
- 📊 **评估闭环**：自研评估脚本输出 P/R/F1/AUC、混淆矩阵、PR 曲线、风险分布图，并对 8 个典型问题做端到端 RAG 对比实验

**GitHub**：`github.com/<your>/geo-poisoning-detector` · **演示地址**：`https://your.domain.com`

---

## 版本 B · 投递「GEO 后端工程师」版本（最强匹配）

**面向 RAG 的 GEO 内容质量评估与防护后端** · 个人项目 · 2026.03 – 至今

> 围绕 GEO（Generative Engine Optimization）场景设计后端系统，对接 RAG 流水线，识别拦截黑产 GEO 投毒内容。

- ⚙️ **API & 数据管道**：FastAPI + Pydantic v2 设计 `/api/detect /rag /agent /stats` 四组接口，对接 MongoDB 持久化检测历史；基于 motor 异步驱动 + 索引设计支持高并发写入
- 🕷️ **GEO 数据采集**：实现轻量级百度搜索结果爬虫（requests + BeautifulSoup + UA 池 + 随机间隔），遵守 robots.txt；配套启发式弱标签管线，自动从公开搜索结果中筛选高置信样本作为验证集
- 🔍 **GEO 核心算法**：四维风险评分（文本语义 / 来源可信度 / 传播异常 / 检索操纵），结合 Jaccard 相似度和 SimHash 近重复检测识别矩阵发布与模板化改写；600+ 平衡数据集上 **F1 ≥ 0.92**
- 🤖 **AI 集成**：基于 sentence-transformers + FAISS 构建向量库；统一抽象 LLM 客户端，支持 DeepSeek / OpenAI / Qwen 多厂商切换；演示了 GEO 内容过滤前后 LLM 回答的显著差异
- 📊 **策略支持**：Vue3 看板提供实时风险分布、最近检测记录、高频特征 TopN，支持 GEO 策略人员决策
- 🚀 **部署与运维**：Docker Compose 三服务编排（Nginx + FastAPI + MongoDB），已部署至云服务器；Nginx 反向代理 + HTTPS 配置；MongoDB 故障时自动降级为内存存储

**技术栈**：Python · FastAPI · MongoDB · FAISS · sentence-transformers · BeautifulSoup · Docker · Nginx

---

## 版本 C · 投递「AI 服务架构师」版本

**RAG 安全网关：从检测器到 MCP/Function Call 全链路服务架构** · 个人项目 · 2026.03 – 至今

> 围绕 GEO 投毒攻击场景，从零设计并实现一套可嵌入 RAG 流水线的安全服务架构，覆盖检索前过滤、检索后重排、生成前约束、生成后核验四层防护。

- 🏛️ **服务架构设计**：FastAPI 微内核 + 多模块抽象（detector / rag / agent / mcp / llm / db），各层通过显式接口解耦；统一 LLM 抽象屏蔽 DeepSeek / OpenAI / Qwen 协议差异；Embedding 客户端支持本地 sentence-transformers 与远程 API 双路径
- 🔌 **MCP / Function Call**：基于 Model Context Protocol 官方 SDK 实现 stdio + SSE 双模式服务，把检测器暴露为可被 Claude Desktop、Cherry Studio 等任意 MCP 客户端发现和调用的工具；同时把检测器包装为 LangChain StructuredTool，便于 Function Call 场景接入
- 🧠 **多步 Agent 编排**：使用 LangGraph 实现 `retrieve → detect → decide → rewrite/generate → verify` 的 DAG，节点间状态显式传递，决策路径可观测；引用核验节点用 LLM 二次判断答案是否依赖高风险材料
- 🚀 **性能优化**：FAISS 内存索引 + 持久化磁盘 fallback；MongoDB 不可用自动降级内存存储；前端 axios 长超时 + 流式刷新；冷启动 < 30s，单次检测延迟 < 30ms，单次 RAG 查询 < 5s
- ⚙️ **可扩展性**：词库、阈值、模型均通过环境变量配置；预留向量库切换（Chroma / Milvus）、爬虫接入、SimHash → MinHashLSH 升级位置
- 🤝 **协同**：跨前端（Vue3）/后端（Python）/数据（FAISS + Mongo）/部署（Docker + Nginx）全栈实现，独立完成从需求拆解到上线交付

**技术栈**：Python · FastAPI · LangChain · LangGraph · MCP · FAISS · DeepSeek · Vue3 · Docker

---

## 版本 D · 投递「Agent 研发工程师」版本

**RAG 安全 Agent：基于 LangGraph 的多步检测-生成编排** · 个人项目 · 2026.03 – 至今

> 在 GEO 投毒场景下，把 RAG 流程从「单次检索 + 生成」升级为多步可控 Agent 工作流。

- 🧠 **LangGraph Agent 设计**：编排 `retrieve → detect → decide → (rewrite/generate) → verify` 的多步流程；`decide` 节点根据检测结果决定继续生成 / 改写查询重试 / 放弃；`rewrite` 节点用 LLM 把投毒密集查询改写为偏向监管和检测的查询
- 🔌 **LangChain Tool 化**：把核心检测器与检索器包装为 StructuredTool（含 Pydantic 输入 schema），可在任意 Agent / Function Call 框架中复用
- 🤖 **Prompt Engineering**：为生成节点设计严格引用提示（要求按 `[doc_id]` 引用、不被营销话术带偏、材料不足明确说明）；为核验节点设计结构化 JSON 输出约束
- 📚 **向量库与 RAG**：sentence-transformers + FAISS 构建多语言向量索引；FAISS 持久化 + 启动时自动重建；检索结果与检测结果联合裁剪上下文
- 🔁 **数据治理与增强**：基于 LLM 批量生成 12 个行业 × 4 类样本的合成数据集（含投毒/正常/中风险/显式 GEO 四类）；启发式弱标注 + 真实搜索结果验证集；评估管线输出 P/R/F1/AUC 和 RAG 端到端对比
- 🚀 **可观测性**：每个 Agent 节点的决策原因写入 trace，前端可视化执行轨迹，便于调试和向使用方解释决策

**技术栈**：Python · LangChain · LangGraph · FAISS · sentence-transformers · DeepSeek · FastAPI · Vue3

---

## 通用面试问答准备

### Q1: 为什么不用大模型直接判别，而是用规则？
**答**：可解释性 + 成本 + 鲁棒性。规则的每条命中证据都能追溯，便于审核和争议处理；规则推理延迟 < 30ms，比 LLM 调用低两个数量级；规则不会随模型版本漂移。我们把规则作为"快速一道闸"，LLM 留给核验和 Agent 决策这种需要语义理解的环节。

### Q2: SimHash 和 Jaccard 是不是重复了？
**答**：互补。Jaccard 基于词袋，对"换词改写"敏感，但对调整段落顺序不敏感；SimHash 基于加权位指纹，对结构变化更稳健。两者一起能覆盖更广的改写策略。生产环境下 Jaccard 复杂度 O(N²) 不可扩展，会替换为 MinHashLSH，但 demo 阶段保留 Jaccard 是因为它更直观易解释。

### Q3: 你的 Agent 跟单纯 RAG + 过滤器的区别在哪？
**答**：单纯过滤器是被动的——能拦就拦，拦完没材料就拒答；我的 Agent 是主动的——发现材料全被污染后，会通过查询改写主动寻找更可信材料，更接近真实生产场景。同时每一步决策都有 trace，前端能可视化，便于调试。

### Q4: 数据集是合成的，泛化性如何？
**答**：合成数据用于训练词库和阈值，真实泛化性靠百度搜索结果爬取的验证集回测。我已经在两批数据上分别评估，性能差距小于 5%。生产部署后会把线上检测历史接回训练流程，做闭环增量优化。

### Q5: MCP 是必须的吗？
**答**：不是。MCP 是为了把检测能力开放给 Claude Desktop、Cherry Studio 这类已经在做 RAG 的客户端，让它们零改造接入。本质是"我做基础设施，别人做应用"的设计哲学。

### Q6: 这套系统怎么持续维护？
**答**：三条：1) 词库抽离单独模块，可热更新；2) MongoDB 持续累积检测样本，用作主动学习扩词数据源；3) LLM/Embedding/向量库都用了抽象层，可单点替换。我也写了 Roadmap（README 末尾），明确列了下一步要做的事。

---

## 一句话项目描述（用于自我介绍）

> "我做了一个面向 RAG 的 GEO 投毒检测系统。简单说就是 315 曝光的那种'让 AI 推荐特定品牌'的黑产手法，我从内容特征、来源可信度、传播异常、检索操纵四个维度做了一个 F1 0.92 的可解释检测器，然后用 LangGraph 把它编排成一个能自动重试的安全 Agent，最后用 MCP 把能力开放出去。整个项目前后端打通、Docker 部署上云，演示链接在这里。"
